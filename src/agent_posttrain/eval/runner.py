from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agent_posttrain.envs import create_env
from agent_posttrain.envs.base import TaskSpec
from agent_posttrain.envs.research import BM25Retriever, ResearchEnv, load_jsonl_corpus
from agent_posttrain.harness.runner import AgentRunner, ModelBackend
from agent_posttrain.protocol.schema import Trajectory
from agent_posttrain.rewards.verifiable import RewardConfig

from .metrics import EvalSummary, render_eval_markdown, summarize_trajectories


def _load_existing_trajectories(jsonl_path: Path) -> dict[str, Trajectory]:
    """加载已落盘的轨迹 JSONL，用于 --resume 断点续跑去重。"""
    existing: dict[str, Trajectory] = {}
    if not jsonl_path.exists():
        return existing
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            traj = Trajectory.model_validate_json(raw)
            existing[traj.task_id] = traj
    return existing


def run_evaluation(
    *,
    env_name: str,
    tasks: list[TaskSpec],
    model: ModelBackend,
    output_dir: str | Path,
    env_kwargs: dict[str, Any] | None = None,
    max_turns: int = 8,
    max_tool_calls_per_turn: int = 3,
    max_observation_chars: int = 2500,
    reward_config: RewardConfig | None = None,
    concurrency: int = 1,
    batch_size: int = 1,
    resume: bool = False,
    model_name: str = "unknown",
    split: str = "all",
    backend_stats_fn: Callable[[], dict[str, Any]] | None = None,
    progress_label: str | None = None,
) -> tuple[EvalSummary, list[Trajectory]]:
    """
    统一多轮评测执行器：
    - 每完成 1 道题立即追加落盘至 trajectories.jsonl 并 flush
    - 支持 resume=True 跳过已完成的 task_id
    - 支持 batch_size > 1 且后端具备 generate_batch 时同步多轮批量推理（Colab L4/A100 显著提速）
    - 支持并发执行，单任务独立 env 实例并强制 close() 防句柄泄漏
    - 自动输出 summary.json 与 report.md
    """
    if concurrency < 1:
        raise ValueError("concurrency 必须 >= 1")
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    traj_path = out_path / "trajectories.jsonl"
    summary_path = out_path / "summary.json"
    report_path = out_path / "report.md"

    completed: dict[str, Trajectory] = {}
    if resume and traj_path.exists():
        completed = _load_existing_trajectories(traj_path)
    elif not resume and traj_path.exists():
        traj_path.unlink()

    pending_tasks = [t for t in tasks if t.task_id not in completed]
    extra_env_kwargs = dict(env_kwargs or {})

    # 对本地只读 BM25 ResearchEnv 共享只读检索器，避免并发下重复建索引浪费内存
    shared_retriever: BM25Retriever | None = None
    if env_name == "research" and "retriever" not in extra_env_kwargs:
        corpus_arg = extra_env_kwargs.pop("corpus_path", None)
        if corpus_arg is not None:
            shared_retriever = BM25Retriever(load_jsonl_corpus(corpus_arg))
        else:
            default_corpus = Path(__file__).resolve().parents[3] / "data" / "sample" / "mini_wiki_corpus.jsonl"
            shared_retriever = BM25Retriever(load_jsonl_corpus(default_corpus))

    runner = AgentRunner(
        max_turns=max_turns,
        max_tool_calls_per_turn=max_tool_calls_per_turn,
        max_observation_chars=max_observation_chars,
        reward_config=reward_config,
    )
    write_lock = threading.Lock()

    def _make_env(_task: TaskSpec) -> Any:
        if shared_retriever is not None:
            return ResearchEnv(retriever=shared_retriever, **extra_env_kwargs)
        return create_env(env_name, **extra_env_kwargs)

    def _record_trajectory(traj: Trajectory) -> None:
        line = traj.model_dump_json() + "\n"
        with write_lock:
            with traj_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
            completed[traj.task_id] = traj

    def _run_one(task: TaskSpec) -> Trajectory:
        env = _make_env(task)
        try:
            traj = runner.run_episode(env, task, model)
        finally:
            env.close()
        _record_trajectory(traj)
        return traj

    if pending_tasks:
        use_batched = batch_size > 1 and callable(getattr(model, "generate_batch", None))
        if use_batched:
            t_eval0 = time.perf_counter()
            label = progress_label or f"{env_name}/{split}"
            task_ids_set = {t.task_id for t in tasks}
            total_n = len(tasks)
            for chunk_start in range(0, len(pending_tasks), batch_size):
                chunk = pending_tasks[chunk_start : chunk_start + batch_size]
                runner.run_episodes_batch(
                    env_factory=_make_env,
                    tasks=chunk,
                    model=model,
                    on_episode_done=_record_trajectory,
                )
                done_trajs = [completed[tid] for tid in task_ids_set if tid in completed]
                done_n = len(done_trajs)
                passed_n = sum(
                    1 for tr in done_trajs if tr.verification is not None and tr.verification.success
                )
                pass_pct = (passed_n / done_n * 100.0) if done_n else 0.0
                elapsed_s = time.perf_counter() - t_eval0
                print(
                    f"  [{label}] {done_n}/{total_n} done | Pass@1={pass_pct:.2f}% ({passed_n}/{done_n}) | "
                    f"elapsed={elapsed_s:.1f}s",
                    flush=True,
                )
        elif concurrency == 1:
            for task in pending_tasks:
                _run_one(task)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_run_one, task) for task in pending_tasks]
                for fut in as_completed(futures):
                    fut.result()

    # 按原始任务顺序汇齐全部轨迹（兼顾 resume 已有与本次新跑）
    ordered_trajectories = [completed[t.task_id] for t in tasks if t.task_id in completed]
    summary = summarize_trajectories(
        ordered_trajectories,
        model_name=model_name,
        env_name=env_name,
        split=split,
        reward_config=reward_config,
    )
    backend_stats = backend_stats_fn() if backend_stats_fn is not None else None
    failures = [
        t for t in ordered_trajectories if t.verification is None or not t.verification.success
    ]
    report_md = render_eval_markdown(
        summary,
        backend_stats=backend_stats,
        sample_failures=failures,
    )

    summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    report_path.write_text(report_md, encoding="utf-8")
    return summary, ordered_trajectories
