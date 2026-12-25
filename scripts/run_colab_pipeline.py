"""
Colab Pro GPU (A100 / L4 / T4) 端到端一键执行脚本（适合在 Colab 终端 tmux 中后台无中断运行）：
1. 校验 GPU 与显存，自动定档（A100/L4 优先原生 bf16 极速训练，OOM 或 T4 自动回退 4-bit QLoRA）
2. GPU 现场重建 24,668 篇语料的 BGE-base FAISS 索引（~15-25s）
3. 确定性重建 qwen3_4b_sft_main（seed=2026，lm_head 3xLR + think_tag_weight=15）
4. Stage 5A：五大现代多轮在线 RLVR 算法同台实训（GRPO / Dr.GRPO / DAPO / GSPO / GiGPO，--freeze-lm-head 护 OOD）
5. Stage 5B：五大 RLVR 模型统一 7 项基准评测（Greedy T=0.0，无 prefill，--resume 断点续跑）
6. Stage 6：生成 10 模型 300dpi 科研图表 + EXPERIMENT_MASTER_REPORT.md，并打包 /content/colab_results.zip
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
ALGOS = ["grpo", "dr_grpo", "dapo", "gspo", "gigpo"]
ORDERED_TAGS = [
    "qwen3_4b_base",
    "qwen3_4b_sft_raw",
    "qwen3_4b_sft_main",
    "qwen3_4b_sft_nomask",
    "qwen3_4b_simpo",
    "qwen3_4b_rl_grpo",
    "qwen3_4b_rl_dr_grpo",
    "qwen3_4b_rl_dapo",
    "qwen3_4b_rl_gspo",
    "qwen3_4b_rl_gigpo",
]


def _run_with_4bit_fallback(cmd: list[str], allow_bf16: bool) -> None:
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    if allow_bf16:
        ret = subprocess.run(cmd, env=env)
        if ret.returncode == 0:
            return
        print(f"[Fallback] 原生 bf16 运行退出码={ret.returncode}，自动切换 --load-in-4bit 重试...", flush=True)
        torch.cuda.empty_cache()
    subprocess.check_call([*cmd, "--load-in-4bit"], env=env)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(root / "src")
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "未检测到 CUDA GPU！"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()

    if vram_gb >= 35.0 and bf16_ok:
        tier, allow_bf16, rl_steps = "A100", True, 10
    elif vram_gb >= 20.0 and bf16_ok:
        tier, allow_bf16, rl_steps = "L4", True, 8
    else:
        tier, allow_bf16, rl_steps = "T4", False, 6

    print(
        f"================ COLAB PIPELINE START ================\n"
        f"[GPU] {gpu_name} | VRAM={vram_gb:.1f} GB | bf16={bf16_ok} | Tier={tier} | allow_bf16={allow_bf16} | rl_steps={rl_steps}",
        flush=True,
    )

    # 1. GPU 重建 dense.faiss
    dense_dir = root / "data/research/dense_index"
    if not (dense_dir / "dense.faiss").exists():
        t0 = time.perf_counter()
        from agent_posttrain.envs.research import DenseVectorRetriever, load_jsonl_corpus

        docs = load_jsonl_corpus(root / "data/research/corpus.jsonl")
        meta = DenseVectorRetriever.build_and_save(
            docs,
            dense_dir,
            model_name="BAAI/bge-base-en-v1.5",
            batch_size=256,
            device="cuda",
        )
        print(f"[FAISS] 重建完成: {meta.model_dump()} (耗时 {time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        print("[FAISS] 已存在 dense.faiss，跳过重建。", flush=True)

    # 2. 确定性重建 qwen3_4b_sft_main
    sft_dir = root / "outputs/checkpoints/qwen3_4b_sft_main"
    if not (sft_dir / "final/adapter_config.json").exists():
        print("\n=== [Step 2/5] 重建确定性基座 SFT: qwen3_4b_sft_main ===", flush=True)
        sft_cmd = [
            sys.executable,
            "scripts/train_local_sft.py",
            "--model",
            MODEL_ID,
            "--dataset",
            "data/processed/dual_domain_sft/sft_curated.jsonl",
            "--output-dir",
            str(sft_dir),
            "--mask-observations",
            "true",
            "--include-lm-head",
            "true",
            "--lm-head-lr-mult",
            "3.0",
            "--think-tag-weight",
            "15.0",
            "--grad-accum",
            "4",
            "--epochs",
            "2",
            "--lr",
            "1.5e-4",
            "--max-length",
            "3584",
            "--seed",
            "2026",
        ]
        _run_with_4bit_fallback(sft_cmd, allow_bf16=allow_bf16)
        for ep in ("epoch_1", "epoch_2"):
            ep_p = sft_dir / ep
            if ep_p.exists():
                shutil.rmtree(ep_p)
    else:
        print("[SFT] 已存在 qwen3_4b_sft_main/final，跳过。", flush=True)

    # 3. Stage 5A：五大现代多轮在线 RLVR 算法同台实训
    for algo in ALGOS:
        out_dir = root / f"outputs/checkpoints/qwen3_4b_rl_{algo}"
        if (out_dir / "final/adapter_config.json").exists() and (out_dir / "rl_history.jsonl").exists():
            print(f"[RL:{algo}] 已完成，跳过。", flush=True)
            continue
        print(f"\n=== [Step 3/5 Stage 5A Colab-{tier}] 在线多轮 RLVR: {algo} (steps={rl_steps}) ===", flush=True)
        rl_cmd = [
            sys.executable,
            "scripts/train_local_rl.py",
            "--algo",
            algo,
            "--model",
            MODEL_ID,
            "--sft-adapter",
            str(sft_dir / "final"),
            "--tasks",
            "data/processed/rl_dual_domain_golden_pool.jsonl",
            "--corpus",
            "data/research/corpus.jsonl",
            "--dense-index",
            "data/research/dense_index",
            "--transient-error-prob",
            "0.25",
            "--output-dir",
            str(out_dir),
            "--steps",
            str(rl_steps),
            "--prompts-per-step",
            "2",
            "--group-size",
            "4",
            "--ppo-epochs",
            "2",
            "--temperature",
            "1.0",
            "--max-tokens",
            "512",
            "--max-length",
            "3584",
            "--max-turns",
            "6",
            "--lr",
            "1.2e-5",
            "--format-bonus-mode",
            "require_positive_outcome",
            "--dense-device",
            "auto",
            "--freeze-lm-head",
            "--seed",
            "2026",
        ]
        _run_with_4bit_fallback(rl_cmd, allow_bf16=allow_bf16)

    # 4. Stage 5B：统一 7 项基准评测（原生 bf16 merge_and_unload + GPU Dense 检索）
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(root / "src")
    for algo in ALGOS:
        tag = f"qwen3_4b_rl_{algo}"
        eval_dir = root / f"outputs/eval/{tag}"
        if (eval_dir / "suite_summary.json").exists():
            print(f"[Eval:{tag}] 已存在 suite_summary.json，跳过。", flush=True)
            continue
        print(f"\n=== [Step 4/5 Stage 5B Unified 7-Benchmark Eval] {tag} ===", flush=True)
        eval_cmd = [
            sys.executable,
            "scripts/run_model_eval_suite.py",
            "--model",
            MODEL_ID,
            "--adapter-path",
            f"outputs/checkpoints/{tag}/final",
            "--tag",
            tag,
            "--max-tokens",
            "768",
            "--max-turns",
            "8",
            "--dense-device",
            "auto",
            "--resume",
        ]
        subprocess.check_call(eval_cmd, env=env)
        print((eval_dir / "SUITE_SUMMARY.md").read_text(encoding="utf-8"), flush=True)

    # 5. Stage 6：生成 10 模型 300dpi 图表、总报告并打包 /content/colab_results.zip
    print("\n=== [Step 5/5 Stage 6] 生成 10 模型图表与总报告并打包结果 ===", flush=True)
    subprocess.check_call(
        [sys.executable, "scripts/generate_experiment_report.py", "--tags", *ORDERED_TAGS],
        env=env,
    )
    report_p = root / "outputs/eval/EXPERIMENT_MASTER_REPORT.md"
    print(report_p.read_text(encoding="utf-8"), flush=True)

    res_zip = Path("/content/colab_results.zip")
    with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((root / "outputs/eval").rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(root).as_posix())
        for p in sorted((root / "outputs/checkpoints").glob("*/rl_history.jsonl")):
            zf.write(p, p.relative_to(root).as_posix())
        for p in sorted((root / "outputs/checkpoints").glob("*/train_history.jsonl")):
            zf.write(p, p.relative_to(root).as_posix())
        for p in sorted((root / "docs/figures").glob("*.png")):
            zf.write(p, p.relative_to(root).as_posix())

    print(
        f"\n=== ALL COLAB STAGES COMPLETE IN {(time.perf_counter() - t_all)/60:.1f} MIN ===\n"
        f"[Export] {res_zip} ({res_zip.stat().st_size / (1024*1024):.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
