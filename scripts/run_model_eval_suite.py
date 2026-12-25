"""
单次加载模型完成全套 7 项统一基准评测（避免重复加载显存）：
1. ToolSandbox-ID (60 题分层)
2. ToolSandbox-OOD (45 题分层)
3. Research-ID (30 题, BM25 + FAISS Dense RRF 混合检索)
4. Research-OOD (30 题, 15 2Wiki + 15 MuSiQue, 混合检索)
5. GSM8K (HF openai/gsm8k test 前 40 题，防通用数学遗忘)
6. IFEval (格式硬约束防遗忘)
7. BFCL-AST (外部工具调用泛化参考)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# 允许直接加载同目录 run_external_benchmarks 中的核心评测函数
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_external_benchmarks import run_external_benchmark  # noqa: E402

from agent_posttrain.backends import LocalTransformersBackend, LocalTransformersConfig
from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    load_jsonl_corpus,
)
from agent_posttrain.eval import load_tasks_from_jsonl, run_evaluation
from agent_posttrain.rewards import RewardConfig


def _fmt_opt_pct(val: float | None) -> str:
    return f"`{val * 100:.2f}%`" if val is not None else "N/A"


def _fmt_plain_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="单次加载本地模型运行全套 7 项统一基准评测")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--tag", default="qwen3_4b_base", help="实验版本标签")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--enable-thinking", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--ts-id-limit", type=int, default=60)
    parser.add_argument("--ts-ood-limit", type=int, default=45)
    parser.add_argument("--res-id-limit", type=int, default=30)
    parser.add_argument("--res-ood-limit", type=int, default=30)
    parser.add_argument("--gsm8k-limit", type=int, default=40)
    parser.add_argument("--gsm8k-source", choices=["hf", "sample"], default="hf")
    parser.add_argument("--skip-research", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument("--dense-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_dir) if args.output_dir else (root / "outputs" / "eval" / args.tag)
    out_root.mkdir(parents=True, exist_ok=True)
    subsets = root / "data" / "eval_subsets"
    reward_cfg = RewardConfig.from_yaml(root / "configs" / "protocol.yaml")

    t_start = time.perf_counter()
    thinking_flag = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    print(f"[Suite:{args.tag}] 加载模型: {args.model} (adapter={args.adapter_path}, 4bit={args.load_in_4bit})", flush=True)
    backend = LocalTransformersBackend(
        LocalTransformersConfig(
            model=args.model,
            adapter_path=args.adapter_path,
            load_in_4bit=args.load_in_4bit,
            temperature=0.0,
            max_tokens=args.max_tokens,
            stop=["<tool_response>"],
            enable_thinking=thinking_flag,
        )
    )
    model_label = f"{args.model}+lora({Path(args.adapter_path).name})" if args.adapter_path else args.model

    results: dict[str, Any] = {"tag": args.tag, "model_label": model_label, "benchmarks": {}}

    try:
        # 1. ToolSandbox-ID
        ts_id_tasks = load_tasks_from_jsonl(subsets / "tool_sandbox_dev_id_60.jsonl")[: args.ts_id_limit]
        print(f"[1/5] 评测 ToolSandbox-ID ({len(ts_id_tasks)} 题)...", flush=True)
        s_ts_id, _ = run_evaluation(
            env_name="tool_sandbox",
            tasks=ts_id_tasks,
            model=backend,
            output_dir=out_root / "tool_sandbox_id",
            max_turns=args.max_turns,
            reward_config=reward_cfg,
            concurrency=1,
            resume=args.resume,
            model_name=model_label,
            split="dev_id",
            backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
        )
        results["benchmarks"]["tool_sandbox_id"] = s_ts_id.model_dump()
        print(
            f"  -> ToolSandbox-ID: Pass@1={s_ts_id.pass_at_1*100:.2f}% | AvgScore={s_ts_id.avg_score:.4f} | "
            f"Format={_fmt_plain_pct(s_ts_id.format_valid_ratio)} | Recovery={_fmt_plain_pct(s_ts_id.error_recovery_rate)} | "
            f"SideEffectViol={_fmt_plain_pct(s_ts_id.side_effect_violation_rate)}",
            flush=True,
        )

        # 2. ToolSandbox-OOD
        ts_ood_tasks = load_tasks_from_jsonl(subsets / "tool_sandbox_test_ood_45.jsonl")[: args.ts_ood_limit]
        print(f"[2/5] 评测 ToolSandbox-OOD ({len(ts_ood_tasks)} 题)...", flush=True)
        s_ts_ood, _ = run_evaluation(
            env_name="tool_sandbox",
            tasks=ts_ood_tasks,
            model=backend,
            output_dir=out_root / "tool_sandbox_ood",
            max_turns=args.max_turns,
            reward_config=reward_cfg,
            concurrency=1,
            resume=args.resume,
            model_name=model_label,
            split="test_ood",
            backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
        )
        results["benchmarks"]["tool_sandbox_ood"] = s_ts_ood.model_dump()
        print(
            f"  -> ToolSandbox-OOD: Pass@1={s_ts_ood.pass_at_1*100:.2f}% | AvgScore={s_ts_ood.avg_score:.4f} | "
            f"Format={_fmt_plain_pct(s_ts_ood.format_valid_ratio)} | Recovery={_fmt_plain_pct(s_ts_ood.error_recovery_rate)} | "
            f"SideEffectViol={_fmt_plain_pct(s_ts_ood.side_effect_violation_rate)}",
            flush=True,
        )

        # 3 & 4. Research-ID + Research-OOD（使用 BM25 + FAISS Dense RRF 混合检索；Dense 查询走 CPU 留出全部 GPU 给 LLM）
        if not args.skip_research:
            print("[3/5] 加载环境 A 24,668 篇语料 + FAISS Dense 混合检索器（Dense query 放 CPU 保显存）...", flush=True)
            docs = load_jsonl_corpus(root / "data" / "research" / "corpus.jsonl")
            bm25 = BM25Retriever(docs)
            dense_dir = root / "data" / "research" / "dense_index"
            if (dense_dir / "dense.faiss").exists():
                if args.dense_device == "auto":
                    import torch

                    vram_gb = (
                        torch.cuda.get_device_properties(0).total_memory / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    dense_dev = "cuda" if vram_gb >= 15.0 else "cpu"
                else:
                    dense_dev = args.dense_device
                dense = DenseVectorRetriever.load(dense_dir, docs, device=dense_dev)
                hybrid_retriever: Any = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
                retriever_mode = "hybrid_bm25_faiss_rrf"
            else:
                hybrid_retriever = bm25
                retriever_mode = "bm25_only"
            results["research_retriever"] = retriever_mode

            res_id_tasks = load_tasks_from_jsonl(subsets / "research_dev_id_30.jsonl")[: args.res_id_limit]
            print(f"[3/5] 评测 Research-ID ({len(res_id_tasks)} 题, {retriever_mode})...", flush=True)
            s_res_id, _ = run_evaluation(
                env_name="research",
                tasks=res_id_tasks,
                model=backend,
                output_dir=out_root / "research_id",
                env_kwargs={"retriever": hybrid_retriever},
                max_turns=args.max_turns,
                reward_config=reward_cfg,
                concurrency=1,
                resume=args.resume,
                model_name=model_label,
                split="dev_id",
                backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
            )
            results["benchmarks"]["research_id"] = s_res_id.model_dump()
            print(
                f"  -> Research-ID: Pass@1={s_res_id.pass_at_1*100:.2f}% | AvgScore={s_res_id.avg_score:.4f} | "
                f"Format={s_res_id.format_valid_ratio*100:.2f}%",
                flush=True,
            )

            res_ood_tasks = load_tasks_from_jsonl(subsets / "research_test_ood_30.jsonl")[: args.res_ood_limit]
            print(f"[4/5] 评测 Research-OOD ({len(res_ood_tasks)} 题, {retriever_mode})...", flush=True)
            s_res_ood, _ = run_evaluation(
                env_name="research",
                tasks=res_ood_tasks,
                model=backend,
                output_dir=out_root / "research_ood",
                env_kwargs={"retriever": hybrid_retriever},
                max_turns=args.max_turns,
                reward_config=reward_cfg,
                concurrency=1,
                resume=args.resume,
                model_name=model_label,
                split="test_ood",
                backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
            )
            results["benchmarks"]["research_ood"] = s_res_ood.model_dump()
            print(
                f"  -> Research-OOD: Pass@1={s_res_ood.pass_at_1*100:.2f}% | AvgScore={s_res_ood.avg_score:.4f} | "
                f"Format={s_res_ood.format_valid_ratio*100:.2f}%",
                flush=True,
            )

        # 5. 外部防遗忘与工具泛化基准
        if not args.skip_external:
            ext_dir = out_root / "external"
            print(f"[5/5] 评测外部回归基准 (GSM8K={args.gsm8k_limit} / IFEval / BFCL-AST)...", flush=True)
            ext_res = {}
            ext_res["gsm8k"] = run_external_benchmark(
                benchmark="gsm8k",
                model=backend,
                model_name=model_label,
                output_dir=ext_dir,
                source=args.gsm8k_source,
                limit=args.gsm8k_limit,
            )
            ext_res["ifeval"] = run_external_benchmark(
                benchmark="ifeval",
                model=backend,
                model_name=model_label,
                output_dir=ext_dir,
                source="sample",
                limit=20,
            )
            ext_res["bfcl_ast"] = run_external_benchmark(
                benchmark="bfcl_ast",
                model=backend,
                model_name=model_label,
                output_dir=ext_dir,
                source="sample",
                limit=20,
            )
            results["benchmarks"]["external"] = ext_res
            print(
                f"  -> External: GSM8K={ext_res['gsm8k']['accuracy']*100:.1f}% ({ext_res['gsm8k']['passed']}/{ext_res['gsm8k']['total']}) | "
                f"IFEval={ext_res['ifeval']['accuracy']*100:.1f}% | BFCL-AST={ext_res['bfcl_ast']['accuracy']*100:.1f}%",
                flush=True,
            )

        results["backend_stats"] = backend.snapshot_stats().model_dump()
        results["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    finally:
        backend.close()

    (out_root / "suite_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 输出可读汇总表
    lines = [
        f"# 统一评测套件成绩单：`{args.tag}`",
        "",
        f"- **模型**：`{model_label}`",
        f"- **总耗时**：`{results['elapsed_sec']}s`",
        f"- **累计推理调用**：`{results['backend_stats']['num_calls']}` 次，`{results['backend_stats']['total_tokens']}` tokens",
        "",
        "| 评测集 | 题数 | Pass@1 | Avg Score | 格式合法率 | 报错自恢复率 | 重复调用率 | 副作用违规率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in [
        ("tool_sandbox_id", "ToolSandbox-ID"),
        ("tool_sandbox_ood", "ToolSandbox-OOD"),
        ("research_id", "Research-ID (Hybrid)"),
        ("research_ood", "Research-OOD (Hybrid)"),
    ]:
        b = results["benchmarks"].get(key)
        if not b:
            continue
        lines.append(
            f"| **{label}** | {b['total_tasks']} | **{b['pass_at_1']*100:.2f}%** | `{b['avg_score']:.4f}` | "
            f"{_fmt_opt_pct(b.get('format_valid_ratio'))} | {_fmt_opt_pct(b.get('error_recovery_rate'))} | "
            f"{_fmt_opt_pct(b.get('duplicate_call_rate'))} | {_fmt_opt_pct(b.get('side_effect_violation_rate'))} |"
        )
    ext = results["benchmarks"].get("external")
    if ext:
        lines.extend(["", "## 外部防遗忘与工具泛化基线", ""])
        for ek, ev in ext.items():
            lines.append(f"- **{ek.upper()}** (`{ev['source']}`): `{ev['accuracy']*100:.2f}%` ({ev['passed']}/{ev['total']})")

    (out_root / "SUITE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] 全套评测完成 -> {out_root / 'SUITE_SUMMARY.md'} (耗时 {results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
