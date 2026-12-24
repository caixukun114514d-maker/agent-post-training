from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agent_posttrain.envs.tool_sandbox import (
    check_dataset_leakage,
    generate_tool_sandbox_dataset,
    verify_oracle_solvability,
)
from agent_posttrain.eval import save_tasks_to_jsonl


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="生成环境 B（SQLite 电商沙箱）大规模 ID/OOD 题库并执行 Oracle 校验")
    parser.add_argument("--train-size", type=int, default=840, help="ID 训练集题量")
    parser.add_argument("--dev-size", type=int, default=150, help="ID 验证集题量")
    parser.add_argument("--ood-size", type=int, default=99, help="Held-out OOD 测试集题量")
    parser.add_argument("--seed", type=int, default=2026, help="固定随机种子")
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "data" / "tool_sandbox"),
        help="输出目录（默认 data/tool_sandbox，已被 .gitignore 忽略）",
    )
    parser.add_argument("--skip-oracle", action="store_true", help="跳过 Oracle 100% 通关校验（不推荐）")
    args = parser.parse_args()

    bundle = generate_tool_sandbox_dataset(
        train_size=args.train_size,
        dev_size=args.dev_size,
        ood_size=args.ood_size,
        seed=args.seed,
    )

    leakage = check_dataset_leakage(bundle.train, bundle.dev_id, bundle.test_ood)
    if leakage:
        raise RuntimeError(f"零泄漏校验失败: {leakage}")

    all_tasks = bundle.train + bundle.dev_id + bundle.test_ood
    oracle_passed = len(all_tasks)
    if not args.skip_oracle:
        oracle_passed, failed = verify_oracle_solvability(all_tasks, bundle.oracles)
        if failed:
            raise RuntimeError(f"Oracle 校验失败（{len(failed)} 题未通过）: {failed[:10]}")

    out_dir = Path(args.output_dir)
    save_tasks_to_jsonl(bundle.train, out_dir / "train.jsonl")
    save_tasks_to_jsonl(bundle.dev_id, out_dir / "dev_id.jsonl")
    save_tasks_to_jsonl(bundle.test_ood, out_dir / "test_ood.jsonl")

    manifest = {
        "seed": args.seed,
        "counts": {
            "train": len(bundle.train),
            "dev_id": len(bundle.dev_id),
            "test_ood": len(bundle.test_ood),
        },
        "oracle_verified": not args.skip_oracle,
        "oracle_passed": oracle_passed,
        "template_distribution": {
            "train": dict(Counter(t.metadata.get("template") for t in bundle.train)),
            "dev_id": dict(Counter(t.metadata.get("template") for t in bundle.dev_id)),
            "test_ood": dict(Counter(t.metadata.get("template") for t in bundle.test_ood)),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"生成完成并校验通过 -> {out_dir}")
    print(json.dumps(manifest["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
