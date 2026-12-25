"""
将考场 B（ToolSandbox）与考场 A（Deep Research）各自通过 RFT 门禁的采样数据合并为统一双域训练集：
- 输出 `sft_curated.jsonl`（双域精品 SFT）
- 输出 `sft_unfiltered.jsonl`（未过滤大池，用于 LIMO 质/量消融）
- 输出 `dpo_pairs.jsonl`（真实正负轨迹离线偏好对，用于 SimPO 消融）
- 执行与 dev/ood 评测集的零泄漏校验，输出 `dataset_stats.json`
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_user_prompts_from_tasks(paths: list[Path]) -> set[str]:
    prompts: set[str] = set()
    for p in paths:
        for row in _load_jsonl(p):
            val = str(row.get("prompt") or "").strip().lower()
            if val:
                prompts.add(val)
    return prompts


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="合并双域 RFT 采样产物并执行零泄漏校验")
    parser.add_argument("--tool-dir", default=str(root / "data" / "processed" / "tool_sandbox_sft"))
    parser.add_argument("--research-dir", default=str(root / "data" / "processed" / "research_sft"))
    parser.add_argument("--output-dir", default=str(root / "data" / "processed" / "dual_domain_sft"))
    parser.add_argument(
        "--research-upsample",
        type=int,
        default=2,
        help="当 Research 通过条数明显少于 ToolSandbox 时，适度上采样倍数（默认 2，防双域梯度被单域淹没）",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    tool_dir = Path(args.tool_dir)
    res_dir = Path(args.research_dir)
    out_dir = Path(args.output_dir)

    tool_cur = _load_jsonl(tool_dir / "sft_curated.jsonl")
    res_cur = _load_jsonl(res_dir / "sft_curated.jsonl")
    tool_raw = _load_jsonl(tool_dir / "sft_unfiltered.jsonl")
    res_raw = _load_jsonl(res_dir / "sft_unfiltered.jsonl")
    tool_dpo = _load_jsonl(tool_dir / "dpo_pairs.jsonl")
    res_dpo = _load_jsonl(res_dir / "dpo_pairs.jsonl")

    # 仅在 Research 条数不足 ToolSandbox 的 1/3 时适度上采样，保证两域梯度均衡
    res_cur_balanced = list(res_cur)
    upsample_used = 1
    if res_cur and tool_cur and args.research_upsample > 1 and len(res_cur) * 3 < len(tool_cur):
        upsample_used = args.research_upsample
        res_cur_balanced = res_cur * upsample_used

    merged_cur = list(tool_cur) + res_cur_balanced
    merged_raw = list(tool_raw) + list(res_raw)
    merged_dpo = list(tool_dpo) + list(res_dpo)

    rng = random.Random(args.seed)
    rng.shuffle(merged_cur)
    rng.shuffle(merged_raw)
    rng.shuffle(merged_dpo)

    # 零数据泄漏校验：核查训练集 user prompt 与全部 dev/ood 测试集完全零交集
    eval_files = [
        root / "data" / "tool_sandbox" / "dev_id.jsonl",
        root / "data" / "tool_sandbox" / "test_ood.jsonl",
        root / "data" / "research" / "dev_id.jsonl",
        root / "data" / "research" / "test_ood_2wiki.jsonl",
        root / "data" / "research" / "test_ood_musique.jsonl",
    ]
    eval_prompts = _extract_user_prompts_from_tasks(eval_files)
    leak_count = 0
    for rec in merged_cur:
        msgs = rec.get("messages") or []
        user_prompt = next((str(m.get("content", "")).strip().lower() for m in msgs if m.get("role") == "user"), "")
        if user_prompt and user_prompt in eval_prompts:
            leak_count += 1
    if leak_count > 0:
        raise SystemExit(f"[FATAL] 检测到 {leak_count} 条双域 SFT 训练样本与 dev/ood 测试集存在 prompt 重叠！")

    _write_jsonl(merged_cur, out_dir / "sft_curated.jsonl")
    _write_jsonl(merged_raw, out_dir / "sft_unfiltered.jsonl")
    _write_jsonl(merged_dpo, out_dir / "dpo_pairs.jsonl")

    env_counts = Counter(str(r.get("env_name", "unknown")) for r in merged_cur)
    rec_cnt = sum(1 for r in merged_cur if r.get("has_error_recovery"))
    stats = {
        "tool_sandbox_curated_unique": len(tool_cur),
        "research_curated_unique": len(res_cur),
        "research_upsample_factor": upsample_used,
        "merged_sft_curated_count": len(merged_cur),
        "merged_sft_unfiltered_count": len(merged_raw),
        "merged_dpo_pairs_count": len(merged_dpo),
        "env_distribution": dict(env_counts),
        "error_recovery_count": rec_cnt,
        "error_recovery_ratio": round(rec_cnt / len(merged_cur), 4) if merged_cur else 0.0,
        "leakage_vs_eval_count": leak_count,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== 双域 SFT/DPO 合并与零泄漏校验完成 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
