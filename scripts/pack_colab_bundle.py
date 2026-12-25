"""
将 agent-post-training 打包为极简、安全、自包含的 Colab 迁移包（约 6–8 MB）：
- 包含核心源码 (src/, scripts/, configs/, pyproject.toml)
- 包含分层评测集、双域 SFT/RL 数据池与 Research 原始语料（Colab GPU 15 秒现场重建 dense.faiss）
- 包含本地已完成的 Phase 2 五组模型统一评测成绩单与训练日志（便于 Colab 端一键出 10 模型全家福对比图）
- 严格排除 .env、.venv、.git、大体积 checkpoint 与未提交临时文件
"""

from __future__ import annotations

import zipfile
from pathlib import Path


def build_colab_bundle(root: Path, out_zip: Path) -> tuple[int, float]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    include_dirs = [
        "src",
        "scripts",
        "configs",
        "data/eval_subsets",
    ]
    include_files = [
        "pyproject.toml",
        "README.md",
        "data/research/corpus.jsonl",
        "data/processed/dual_domain_sft/sft_curated.jsonl",
        "data/processed/rl_dual_domain_golden_pool.jsonl",
        "outputs/checkpoints/qwen3_4b_sft_main/train_history.jsonl",
        "outputs/checkpoints/qwen3_4b_sft_raw/train_history.jsonl",
        "outputs/checkpoints/qwen3_4b_simpo/simpo_history.jsonl",
    ]
    phase2_tags = [
        "qwen3_4b_base",
        "qwen3_4b_sft_raw",
        "qwen3_4b_sft_main",
        "qwen3_4b_sft_nomask",
        "qwen3_4b_simpo",
    ]
    for tag in phase2_tags:
        include_files.append(f"outputs/eval/{tag}/suite_summary.json")
        include_files.append(f"outputs/eval/{tag}/SUITE_SUMMARY.md")

    skip_parts = {"__pycache__", ".pytest_cache", ".git", ".venv"}
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_dir in include_dirs:
            d = root / rel_dir
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in skip_parts for part in p.parts) or p.suffix == ".pyc":
                    continue
                arcname = p.relative_to(root).as_posix()
                zf.write(p, arcname)
                count += 1

        for rel_file in include_files:
            p = root / rel_file
            if p.exists() and p.is_file():
                zf.write(p, p.relative_to(root).as_posix())
                count += 1

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    return count, size_mb


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_zip = root / "outputs" / "colab_bundle" / "agent_post_training_lite.zip"
    count, size_mb = build_colab_bundle(root, out_zip)
    print(f"[Colab Bundle] Packed {count} files -> {out_zip} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
