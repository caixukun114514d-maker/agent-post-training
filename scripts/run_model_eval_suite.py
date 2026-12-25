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
from agent_posttrain.eval import (
    get_sample_bfcl_ast_tasks,
    get_sample_gsm8k_tasks,
    get_sample_ifeval_tasks,
    load_tasks_from_jsonl,
    run_evaluation,
)
from agent_posttrain.rewards import RewardConfig

DENSE_CUDA_MIN_VRAM_GB = 20.0


def _fmt_opt_pct(val: float | None) -> str:
    return f"`{val * 100:.2f}%`" if val is not None else "N/A"


def _fmt_plain_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def resolve_dense_device(
    requested: str,
    *,
    cuda_available: bool | None = None,
    vram_gb: float | None = None,
) -> str:
    """
    解析 Dense 检索编码器运行设备：
    - auto：GPU 总显存 >= 20 GB（Colab L4 24GB / A100 / H100）走 cuda；12–16 GB（RTX 5070 / Colab T4）或无 GPU 走 cpu
    - cuda：有 CUDA 走 cuda，否则安全回退 cpu
    - cpu：强制走 cpu
    """
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if cuda_available is None or (req == "auto" and vram_gb is None):
        import torch

        if cuda_available is None:
            cuda_available = bool(torch.cuda.is_available())
        if vram_gb is None:
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if cuda_available
                else 0.0
            )
    if req == "cuda":
        return "cuda" if cuda_available else "cpu"
    if req == "auto":
        return "cuda" if (cuda_available and (vram_gb or 0.0) >= DENSE_CUDA_MIN_VRAM_GB) else "cpu"
    raise ValueError(f"不支持的 --dense-device 取值: {requested}")


def _load_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _expected_external_spec(gsm8k_source: str, gsm8k_limit: int) -> dict[str, tuple[str, int]]:
    exp_gsm8k = (
        min(gsm8k_limit, len(get_sample_gsm8k_tasks()))
        if gsm8k_source == "sample"
        else gsm8k_limit
    )
    return {
        "gsm8k": (gsm8k_source, exp_gsm8k),
        "ifeval": ("sample", min(20, len(get_sample_ifeval_tasks()))),
        "bfcl_ast": ("sample", min(20, len(get_sample_bfcl_ast_tasks()))),
    }


def is_suite_complete(
    out_root: Path,
    *,
    expected_internal: dict[str, int],
    expected_external: dict[str, tuple[str, int]] | None,
) -> bool:
    """检查 suite_summary.json 是否已包含本次请求的全部完整基准结果。"""
    data = _load_json_if_valid(out_root / "suite_summary.json")
    if not data:
        return False
    benchmarks = data.get("benchmarks")
    if not isinstance(benchmarks, dict):
        return False
    for key, exp_n in expected_internal.items():
        b = benchmarks.get(key)
        if not isinstance(b, dict) or int(b.get("total_tasks", -1)) < exp_n:
            return False
    if expected_external is not None:
        ext = benchmarks.get("external")
        if not isinstance(ext, dict):
            return False
        for ek, (exp_src, exp_n) in expected_external.items():
            eb = ext.get(ek)
            if (
                not isinstance(eb, dict)
                or eb.get("source") != exp_src
                or int(eb.get("total", -1)) < exp_n
            ):
                return False
    return True


def load_completed_internal_summary(sub_dir: Path, expected_tasks: int) -> dict[str, Any] | None:
    """当某子基准已有完整 summary.json 与 trajectories.jsonl 时直接复用。"""
    summary = _load_json_if_valid(sub_dir / "summary.json")
    if not summary:
        return None
    if int(summary.get("total_tasks", -1)) != expected_tasks:
        return None
    if _count_jsonl_lines(sub_dir / "trajectories.jsonl") < expected_tasks:
        return None
    return summary


def load_completed_external_summary(
    ext_dir: Path,
    benchmark: str,
    expected_source: str,
    expected_total: int,
) -> dict[str, Any] | None:
    """当某外部基准已有完整 <benchmark>_summary.json 与 details.jsonl 时直接复用。"""
    summary = _load_json_if_valid(ext_dir / f"{benchmark}_summary.json")
    if not summary:
        return None
    if summary.get("benchmark") != benchmark or summary.get("source") != expected_source:
        return None
    if int(summary.get("total", -1)) != expected_total:
        return None
    if _count_jsonl_lines(ext_dir / f"{benchmark}_details.jsonl") < expected_total:
        return None
    return summary


class _StageProgressBackend:
    """
    轻量透传进度代理：
    - 100% 透传 generate(messages) 输入与输出，不改动任何 prompt / 采样 / stop 语义；
    - 在单题推进及长多轮心跳时实时 flush 打印吞吐与耗时，避免 Colab 长时间静默误判卡死。
    """

    def __init__(
        self,
        backend: Any,
        *,
        stage_label: str,
        total_tasks: int,
        initial_done: int = 0,
        log_every_tasks: int = 5,
        heartbeat_sec: float = 20.0,
    ) -> None:
        self._backend = backend
        self._stage_label = stage_label
        self._total_tasks = total_tasks
        self._started_tasks = initial_done
        self._log_every_tasks = max(1, log_every_tasks)
        self._heartbeat_sec = heartbeat_sec
        self._stage_t0 = time.perf_counter()
        self._last_log_t = self._stage_t0
        self._base_stats = backend.snapshot_stats()
        self._turn_in_task = 0

    def _delta_stats(self) -> tuple[int, int, float]:
        cur = self._backend.snapshot_stats()
        return (
            cur.num_calls - self._base_stats.num_calls,
            cur.completion_tokens - self._base_stats.completion_tokens,
            cur.total_latency_sec - self._base_stats.total_latency_sec,
        )

    def _emit_progress(
        self,
        *,
        done_tasks: int,
        active_task: int | None = None,
        active_turn: int | None = None,
    ) -> None:
        now = time.perf_counter()
        self._last_log_t = now
        elapsed = now - self._stage_t0
        d_calls, d_comp, d_lat = self._delta_stats()
        tps = (d_comp / d_lat) if d_lat > 0 else 0.0
        if active_task is not None and active_turn is not None:
            print(
                f"  [{self._stage_label}] 进行中 第 {active_task}/{self._total_tasks} 题 (turn {active_turn}) | "
                f"已完成 {done_tasks}/{self._total_tasks} | {d_calls} calls, {d_comp} tok ({tps:.1f} tok/s) | "
                f"阶段耗时 {elapsed:.1f}s",
                flush=True,
            )
        else:
            print(
                f"  [{self._stage_label}] 进度 {done_tasks}/{self._total_tasks} | "
                f"{d_calls} calls, {d_comp} tok ({tps:.1f} tok/s) | 阶段耗时 {elapsed:.1f}s",
                flush=True,
            )

    def generate(self, messages: list[dict[str, str]]) -> str:
        is_new_episode = not any(m.get("role") == "assistant" for m in messages)
        if is_new_episode:
            if self._turn_in_task > 0 and (
                self._started_tasks % self._log_every_tasks == 0
                or (time.perf_counter() - self._last_log_t) >= self._heartbeat_sec
            ):
                self._emit_progress(done_tasks=self._started_tasks)
            self._started_tasks += 1
            self._turn_in_task = 0

        self._turn_in_task += 1
        out = self._backend.generate(messages)

        if (time.perf_counter() - self._last_log_t) >= self._heartbeat_sec:
            self._emit_progress(
                done_tasks=max(0, self._started_tasks - 1),
                active_task=self._started_tasks,
                active_turn=self._turn_in_task,
            )
        return out

    def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        batch_fn = getattr(self._backend, "generate_batch", None)
        if callable(batch_fn):
            outputs = batch_fn(messages_list)
        else:
            outputs = [self._backend.generate(m) for m in messages_list]

        if (time.perf_counter() - self._last_log_t) >= self._heartbeat_sec:
            now = time.perf_counter()
            self._last_log_t = now
            elapsed = now - self._stage_t0
            d_calls, d_comp, d_lat = self._delta_stats()
            tps = (d_comp / d_lat) if d_lat > 0 else 0.0
            print(
                f"  [{self._stage_label}] 批量推理心跳 (active_bs={len(messages_list)}) | "
                f"{d_calls} calls, {d_comp} tok ({tps:.1f} tok/s) | 阶段耗时 {elapsed:.1f}s",
                flush=True,
            )
        return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单次加载本地模型运行全套 7 项统一基准评测")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--tag", default="qwen3_4b_base", help="实验版本标签")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="推理精度：auto 在 L4/A100/H100/5070 选 bf16，在 T4 回退 fp16，CPU 选 fp32",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        default="auto",
        help="注意力内核实现：auto 在 CUDA 下优先 sdpa 并支持优雅回退",
    )
    parser.add_argument("--enable-thinking", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="批量并行评测大小（默认 1；推荐 Colab L4=12、A100/H100=24、T4=4；支持自动 OOM 折半回退）",
    )
    parser.add_argument("--ts-id-limit", type=int, default=60)
    parser.add_argument("--ts-ood-limit", type=int, default=45)
    parser.add_argument("--res-id-limit", type=int, default=30)
    parser.add_argument("--res-ood-limit", type=int, default=30)
    parser.add_argument("--gsm8k-limit", type=int, default=40)
    parser.add_argument("--gsm8k-source", choices=["hf", "sample"], default="hf")
    parser.add_argument("--skip-research", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument(
        "--dense-device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Dense 检索编码器设备：auto 在 >=20GB 显存（L4/A100/H100）走 cuda，否则 cpu",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-if-done",
        action="store_true",
        help="若 suite_summary.json 或单个子基准已完整落盘则直接跳过（不重复加载模型或重跑）",
    )
    return parser


def _fmt_stage_perf(backend: LocalTransformersBackend, before: Any, elapsed_sec: float) -> str:
    after = backend.snapshot_stats()
    d_calls = after.num_calls - before.num_calls
    d_comp = after.completion_tokens - before.completion_tokens
    d_lat = after.total_latency_sec - before.total_latency_sec
    tps = (d_comp / d_lat) if d_lat > 0 else 0.0
    return f"耗时 {elapsed_sec:.1f}s | {d_calls} calls, {d_comp} tok ({tps:.1f} tok/s)"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须 >= 1")

    out_root = Path(args.output_dir) if args.output_dir else (root / "outputs" / "eval" / args.tag)
    out_root.mkdir(parents=True, exist_ok=True)
    subsets = root / "data" / "eval_subsets"
    reward_cfg = RewardConfig.from_yaml(root / "configs" / "protocol.yaml")

    # 预先加载任务列表，便于 --skip-if-done 在加载 4B 模型前做精确完整度校验
    ts_id_tasks = load_tasks_from_jsonl(subsets / "tool_sandbox_dev_id_60.jsonl")[: args.ts_id_limit]
    ts_ood_tasks = load_tasks_from_jsonl(subsets / "tool_sandbox_test_ood_45.jsonl")[: args.ts_ood_limit]
    res_id_tasks = (
        load_tasks_from_jsonl(subsets / "research_dev_id_30.jsonl")[: args.res_id_limit]
        if not args.skip_research
        else []
    )
    res_ood_tasks = (
        load_tasks_from_jsonl(subsets / "research_test_ood_30.jsonl")[: args.res_ood_limit]
        if not args.skip_research
        else []
    )

    expected_internal: dict[str, int] = {
        "tool_sandbox_id": len(ts_id_tasks),
        "tool_sandbox_ood": len(ts_ood_tasks),
    }
    if not args.skip_research:
        expected_internal["research_id"] = len(res_id_tasks)
        expected_internal["research_ood"] = len(res_ood_tasks)
    expected_external = (
        _expected_external_spec(args.gsm8k_source, args.gsm8k_limit)
        if not args.skip_external
        else None
    )

    if args.skip_if_done and is_suite_complete(
        out_root,
        expected_internal=expected_internal,
        expected_external=expected_external,
    ):
        print(
            f"[Suite:{args.tag}] 已检测到完整评测结果，--skip-if-done 直接跳过 -> {out_root / 'suite_summary.json'}",
            flush=True,
        )
        return

    t_start = time.perf_counter()
    stage_timings_sec: dict[str, float] = {}
    thinking_flag = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    print(
        f"[Suite:{args.tag}] 加载模型: {args.model} "
        f"(adapter={args.adapter_path}, 4bit={args.load_in_4bit}, dtype={args.torch_dtype}, "
        f"attn={args.attn_implementation}, batch_size={args.batch_size})",
        flush=True,
    )
    t_load0 = time.perf_counter()
    backend = LocalTransformersBackend(
        LocalTransformersConfig(
            model=args.model,
            adapter_path=args.adapter_path,
            torch_dtype=args.torch_dtype,
            load_in_4bit=args.load_in_4bit,
            attn_implementation=args.attn_implementation,
            temperature=0.0,
            max_tokens=args.max_tokens,
            stop=["<tool_response>"],
            enable_thinking=thinking_flag,
        )
    )
    stage_timings_sec["model_load"] = round(time.perf_counter() - t_load0, 2)
    print(
        f"[Suite:{args.tag}] 模型就绪 ({stage_timings_sec['model_load']}s) | "
        f"dtype={backend.resolved_dtype} | attn={backend.resolved_attn_implementation or 'default'} | "
        f"adapter_merged={backend.adapter_merged}",
        flush=True,
    )
    model_label = f"{args.model}+lora({Path(args.adapter_path).name})" if args.adapter_path else args.model

    results: dict[str, Any] = {
        "tag": args.tag,
        "model_label": model_label,
        "runtime_info": {
            "resolved_dtype": str(backend.resolved_dtype),
            "attn_implementation": backend.resolved_attn_implementation or "default",
            "load_in_4bit": bool(args.load_in_4bit),
            "adapter_merged": bool(backend.adapter_merged),
            "batch_size": int(args.batch_size),
        },
        "benchmarks": {},
    }

    try:
        # 1. ToolSandbox-ID
        ts_id_dir = out_root / "tool_sandbox_id"
        cached_ts_id = (
            load_completed_internal_summary(ts_id_dir, len(ts_id_tasks)) if args.skip_if_done else None
        )
        if cached_ts_id is not None:
            results["benchmarks"]["tool_sandbox_id"] = cached_ts_id
            stage_timings_sec["tool_sandbox_id"] = 0.0
            print(
                f"[1/5] 跳过 ToolSandbox-ID (已完成 {len(ts_id_tasks)}/{len(ts_id_tasks)} 题 | "
                f"Pass@1={cached_ts_id['pass_at_1']*100:.2f}%)",
                flush=True,
            )
        else:
            print(f"[1/5] 评测 ToolSandbox-ID ({len(ts_id_tasks)} 题)...", flush=True)
            t0 = time.perf_counter()
            stats_before = backend.snapshot_stats()
            init_done = _count_jsonl_lines(ts_id_dir / "trajectories.jsonl") if args.resume else 0
            progress_model = _StageProgressBackend(
                backend,
                stage_label="ToolSandbox-ID",
                total_tasks=len(ts_id_tasks),
                initial_done=min(len(ts_id_tasks), init_done),
                log_every_tasks=5,
            )
            s_ts_id, _ = run_evaluation(
                env_name="tool_sandbox",
                tasks=ts_id_tasks,
                model=progress_model,
                output_dir=ts_id_dir,
                max_turns=args.max_turns,
                reward_config=reward_cfg,
                concurrency=1,
                batch_size=args.batch_size,
                resume=args.resume,
                model_name=model_label,
                split="dev_id",
                backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
                progress_label="ToolSandbox-ID",
            )
            elapsed = time.perf_counter() - t0
            stage_timings_sec["tool_sandbox_id"] = round(elapsed, 2)
            results["benchmarks"]["tool_sandbox_id"] = s_ts_id.model_dump()
            print(
                f"  -> ToolSandbox-ID: Pass@1={s_ts_id.pass_at_1*100:.2f}% | AvgScore={s_ts_id.avg_score:.4f} | "
                f"Format={_fmt_plain_pct(s_ts_id.format_valid_ratio)} | Recovery={_fmt_plain_pct(s_ts_id.error_recovery_rate)} | "
                f"SideEffectViol={_fmt_plain_pct(s_ts_id.side_effect_violation_rate)} | "
                f"{_fmt_stage_perf(backend, stats_before, elapsed)}",
                flush=True,
            )

        # 2. ToolSandbox-OOD
        ts_ood_dir = out_root / "tool_sandbox_ood"
        cached_ts_ood = (
            load_completed_internal_summary(ts_ood_dir, len(ts_ood_tasks)) if args.skip_if_done else None
        )
        if cached_ts_ood is not None:
            results["benchmarks"]["tool_sandbox_ood"] = cached_ts_ood
            stage_timings_sec["tool_sandbox_ood"] = 0.0
            print(
                f"[2/5] 跳过 ToolSandbox-OOD (已完成 {len(ts_ood_tasks)}/{len(ts_ood_tasks)} 题 | "
                f"Pass@1={cached_ts_ood['pass_at_1']*100:.2f}%)",
                flush=True,
            )
        else:
            print(f"[2/5] 评测 ToolSandbox-OOD ({len(ts_ood_tasks)} 题)...", flush=True)
            t0 = time.perf_counter()
            stats_before = backend.snapshot_stats()
            init_done = _count_jsonl_lines(ts_ood_dir / "trajectories.jsonl") if args.resume else 0
            progress_model = _StageProgressBackend(
                backend,
                stage_label="ToolSandbox-OOD",
                total_tasks=len(ts_ood_tasks),
                initial_done=min(len(ts_ood_tasks), init_done),
                log_every_tasks=5,
            )
            s_ts_ood, _ = run_evaluation(
                env_name="tool_sandbox",
                tasks=ts_ood_tasks,
                model=progress_model,
                output_dir=ts_ood_dir,
                max_turns=args.max_turns,
                reward_config=reward_cfg,
                concurrency=1,
                batch_size=args.batch_size,
                resume=args.resume,
                model_name=model_label,
                split="test_ood",
                backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
                progress_label="ToolSandbox-OOD",
            )
            elapsed = time.perf_counter() - t0
            stage_timings_sec["tool_sandbox_ood"] = round(elapsed, 2)
            results["benchmarks"]["tool_sandbox_ood"] = s_ts_ood.model_dump()
            print(
                f"  -> ToolSandbox-OOD: Pass@1={s_ts_ood.pass_at_1*100:.2f}% | AvgScore={s_ts_ood.avg_score:.4f} | "
                f"Format={_fmt_plain_pct(s_ts_ood.format_valid_ratio)} | Recovery={_fmt_plain_pct(s_ts_ood.error_recovery_rate)} | "
                f"SideEffectViol={_fmt_plain_pct(s_ts_ood.side_effect_violation_rate)} | "
                f"{_fmt_stage_perf(backend, stats_before, elapsed)}",
                flush=True,
            )

        # 3 & 4. Research-ID + Research-OOD（使用 BM25 + FAISS Dense RRF 混合检索）
        if not args.skip_research:
            res_id_dir = out_root / "research_id"
            res_ood_dir = out_root / "research_ood"
            cached_res_id = (
                load_completed_internal_summary(res_id_dir, len(res_id_tasks)) if args.skip_if_done else None
            )
            cached_res_ood = (
                load_completed_internal_summary(res_ood_dir, len(res_ood_tasks)) if args.skip_if_done else None
            )

            hybrid_retriever: Any = None
            retriever_mode = "hybrid_bm25_faiss_rrf"
            if cached_res_id is None or cached_res_ood is None:
                dense_dir = root / "data" / "research" / "dense_index"
                dense_dev = resolve_dense_device(args.dense_device)
                results["dense_device"] = dense_dev
                results["runtime_info"]["dense_device"] = dense_dev
                print(
                    f"[3/5] 加载环境 A 24,668 篇语料 + FAISS Dense 混合检索器 (dense_device={dense_dev})...",
                    flush=True,
                )
                t_ret0 = time.perf_counter()
                docs = load_jsonl_corpus(root / "data" / "research" / "corpus.jsonl")
                bm25 = BM25Retriever(docs)
                if (dense_dir / "dense.faiss").exists():
                    dense = DenseVectorRetriever.load(dense_dir, docs, device=dense_dev)
                    hybrid_retriever = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
                    retriever_mode = "hybrid_bm25_faiss_rrf"
                else:
                    hybrid_retriever = bm25
                    retriever_mode = "bm25_only"
                stage_timings_sec["research_retriever_load"] = round(time.perf_counter() - t_ret0, 2)
                print(
                    f"  -> 检索器就绪 ({stage_timings_sec['research_retriever_load']}s, mode={retriever_mode}, dense_device={dense_dev})",
                    flush=True,
                )
            results["research_retriever"] = retriever_mode

            if cached_res_id is not None:
                results["benchmarks"]["research_id"] = cached_res_id
                stage_timings_sec["research_id"] = 0.0
                print(
                    f"[3/5] 跳过 Research-ID (已完成 {len(res_id_tasks)}/{len(res_id_tasks)} 题 | "
                    f"Pass@1={cached_res_id['pass_at_1']*100:.2f}%)",
                    flush=True,
                )
            else:
                print(f"[3/5] 评测 Research-ID ({len(res_id_tasks)} 题, {retriever_mode})...", flush=True)
                t0 = time.perf_counter()
                stats_before = backend.snapshot_stats()
                init_done = _count_jsonl_lines(res_id_dir / "trajectories.jsonl") if args.resume else 0
                progress_model = _StageProgressBackend(
                    backend,
                    stage_label="Research-ID",
                    total_tasks=len(res_id_tasks),
                    initial_done=min(len(res_id_tasks), init_done),
                    log_every_tasks=3,
                )
                s_res_id, _ = run_evaluation(
                    env_name="research",
                    tasks=res_id_tasks,
                    model=progress_model,
                    output_dir=res_id_dir,
                    env_kwargs={"retriever": hybrid_retriever},
                    max_turns=args.max_turns,
                    reward_config=reward_cfg,
                    concurrency=1,
                    batch_size=args.batch_size,
                    resume=args.resume,
                    model_name=model_label,
                    split="dev_id",
                    backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
                    progress_label="Research-ID",
                )
                elapsed = time.perf_counter() - t0
                stage_timings_sec["research_id"] = round(elapsed, 2)
                results["benchmarks"]["research_id"] = s_res_id.model_dump()
                print(
                    f"  -> Research-ID: Pass@1={s_res_id.pass_at_1*100:.2f}% | AvgScore={s_res_id.avg_score:.4f} | "
                    f"Format={s_res_id.format_valid_ratio*100:.2f}% | "
                    f"{_fmt_stage_perf(backend, stats_before, elapsed)}",
                    flush=True,
                )

            if cached_res_ood is not None:
                results["benchmarks"]["research_ood"] = cached_res_ood
                stage_timings_sec["research_ood"] = 0.0
                print(
                    f"[4/5] 跳过 Research-OOD (已完成 {len(res_ood_tasks)}/{len(res_ood_tasks)} 题 | "
                    f"Pass@1={cached_res_ood['pass_at_1']*100:.2f}%)",
                    flush=True,
                )
            else:
                print(f"[4/5] 评测 Research-OOD ({len(res_ood_tasks)} 题, {retriever_mode})...", flush=True)
                t0 = time.perf_counter()
                stats_before = backend.snapshot_stats()
                init_done = _count_jsonl_lines(res_ood_dir / "trajectories.jsonl") if args.resume else 0
                progress_model = _StageProgressBackend(
                    backend,
                    stage_label="Research-OOD",
                    total_tasks=len(res_ood_tasks),
                    initial_done=min(len(res_ood_tasks), init_done),
                    log_every_tasks=3,
                )
                s_res_ood, _ = run_evaluation(
                    env_name="research",
                    tasks=res_ood_tasks,
                    model=progress_model,
                    output_dir=res_ood_dir,
                    env_kwargs={"retriever": hybrid_retriever},
                    max_turns=args.max_turns,
                    reward_config=reward_cfg,
                    concurrency=1,
                    batch_size=args.batch_size,
                    resume=args.resume,
                    model_name=model_label,
                    split="test_ood",
                    backend_stats_fn=lambda: backend.snapshot_stats().model_dump(),
                    progress_label="Research-OOD",
                )
                elapsed = time.perf_counter() - t0
                stage_timings_sec["research_ood"] = round(elapsed, 2)
                results["benchmarks"]["research_ood"] = s_res_ood.model_dump()
                print(
                    f"  -> Research-OOD: Pass@1={s_res_ood.pass_at_1*100:.2f}% | AvgScore={s_res_ood.avg_score:.4f} | "
                    f"Format={s_res_ood.format_valid_ratio*100:.2f}% | "
                    f"{_fmt_stage_perf(backend, stats_before, elapsed)}",
                    flush=True,
                )

        # 5. 外部防遗忘与工具泛化基准
        if not args.skip_external:
            ext_dir = out_root / "external"
            print(f"[5/5] 评测外部回归基准 (GSM8K={args.gsm8k_limit} / IFEval / BFCL-AST)...", flush=True)
            t_ext0 = time.perf_counter()
            ext_before = backend.snapshot_stats()
            ext_res: dict[str, Any] = {}
            assert expected_external is not None

            for bench, run_limit, log_every in [
                ("gsm8k", args.gsm8k_limit, 10),
                ("ifeval", 20, 5),
                ("bfcl_ast", 20, 5),
            ]:
                exp_src, exp_total = expected_external[bench]
                cached_ext = (
                    load_completed_external_summary(ext_dir, bench, exp_src, exp_total)
                    if args.skip_if_done
                    else None
                )
                if cached_ext is not None:
                    ext_res[bench] = cached_ext
                    stage_timings_sec[f"external_{bench}"] = 0.0
                    print(
                        f"  -> 跳过 {bench.upper()} (已完成 {cached_ext['passed']}/{cached_ext['total']} | "
                        f"Acc={cached_ext['accuracy']*100:.1f}%)",
                        flush=True,
                    )
                else:
                    t_b0 = time.perf_counter()
                    progress_model = _StageProgressBackend(
                        backend,
                        stage_label=f"External:{bench.upper()}",
                        total_tasks=exp_total,
                        log_every_tasks=log_every,
                    )
                    ext_res[bench] = run_external_benchmark(
                        benchmark=bench,
                        model=progress_model,
                        model_name=model_label,
                        output_dir=ext_dir,
                        source=exp_src,
                        limit=run_limit,
                        batch_size=args.batch_size,
                    )
                    stage_timings_sec[f"external_{bench}"] = round(time.perf_counter() - t_b0, 2)

            ext_elapsed = time.perf_counter() - t_ext0
            stage_timings_sec["external_total"] = round(ext_elapsed, 2)
            results["benchmarks"]["external"] = ext_res
            print(
                f"  -> External: GSM8K={ext_res['gsm8k']['accuracy']*100:.1f}% ({ext_res['gsm8k']['passed']}/{ext_res['gsm8k']['total']}) | "
                f"IFEval={ext_res['ifeval']['accuracy']*100:.1f}% | BFCL-AST={ext_res['bfcl_ast']['accuracy']*100:.1f}% | "
                f"{_fmt_stage_perf(backend, ext_before, ext_elapsed)}",
                flush=True,
            )

        results["stage_timings_sec"] = stage_timings_sec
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
