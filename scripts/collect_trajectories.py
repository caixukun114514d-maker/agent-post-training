"""
Phase 2 Teacher 多轮轨迹蒸馏、拒绝采样（RFT）、报错自恢复注入与 DPO 偏好对导出脚本。
支持自动加载 .env、逐条落盘断点续跑（--resume）、同题采满即停省额度。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agent_posttrain.backends import (
    LocalTransformersBackend,
    LocalTransformersConfig,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
)
from agent_posttrain.data import (
    RejectionSamplingConfig,
    build_sft_and_dpo_exports,
    load_dotenv_file,
    passes_rejection_gate,
    write_jsonl,
)
from agent_posttrain.envs import create_env
from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    ResearchEnv,
    load_jsonl_corpus,
)
from agent_posttrain.eval import load_tasks_from_jsonl
from agent_posttrain.harness import AgentRunner
from agent_posttrain.protocol.parser import parse_assistant_turn
from agent_posttrain.protocol.schema import Trajectory
from agent_posttrain.rewards import RewardConfig, compute_trajectory_reward


_FIRST_ACTION_RE = re.compile(r"(<tool_call>|<answer>)", re.IGNORECASE)


def _repair_unclosed_think_in_trajectory(traj: Trajectory, reward_config: RewardConfig) -> Trajectory:
    """
    针对 Non-Thinking 模型（如 Qwen3-4B-Instruct-2507）在 `--prefill-think` 采样时常漏写闭合 `</think>` 的现象：
    仅在数据采样清洗期（严禁用于评测期！）对以 `<think>` 开头、后续存在合法 `<tool_call>` 或 `<answer>`、
    但缺少 `</think>` 的轮次，在首个 `<tool_call>` / `<answer>` 前无损插入 `</think>\\n` 并重解析。
    """
    changed = False
    for step in traj.steps:
        raw = step.assistant_raw
        if "<think>" in raw and "</think>" not in raw:
            m = _FIRST_ACTION_RE.search(raw)
            if m:
                think_body = raw[: m.start()].rstrip()
                action_body = raw[m.start() :]
                new_raw = f"{think_body}\n</think>\n{action_body}"
                step.assistant_raw = new_raw
                step.parsed = parse_assistant_turn(new_raw, turn_idx=step.turn_idx)
                changed = True
    if changed:
        traj.reward = compute_trajectory_reward(traj, reward_config)
    return traj

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

TEACHER_DISTILL_SUFFIX = (
    "\n\n[Teacher 轨迹生成硬性约束]\n"
    "1. 每一轮回复必须严格以 `<think>` 开头、以 `</tool_call>` 或 `</answer>` 结尾。\n"
    "2. 严禁臆测尚未通过只读工具查到的 user_id / order_id / product_id 或事实知识；每轮只调用参数已确定的工具，调用后立即停止等待真实 `<tool_response>`。\n"
    "3. 单轮禁止同时输出 `<tool_call>` 与 `<answer>`；若收到错误码，请在 `<think>` 中分析报错原因后再采取合规替代方案。\n"
    "4. 若为英文问答/多跳检索任务，最终 `<answer>...</answer>` 内只放最简洁精准的实体名、Yes/No 或精确数字，不要附带多余解释长句。"
)


def _load_existing_raw(path: Path) -> list[Trajectory]:
    if not path.exists():
        return []
    out: list[Trajectory] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(Trajectory.model_validate_json(s))
    return out


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_protocol = project_root / "configs" / "protocol.yaml"

    parser = argparse.ArgumentParser(description="Teacher 多轮采样 + 拒绝采样 RFT + SFT/DPO 导出")
    parser.add_argument("--env", choices=["research", "tool_sandbox"], default="tool_sandbox")
    parser.add_argument("--tasks", required=True, help="仅传入 ID 训练集 JSONL（严禁传入 dev/ood！）")
    parser.add_argument("--corpus", default=None, help="环境 A 语料路径（可选）")
    parser.add_argument("--dense-index", default=None, help="环境 A FAISS 索引目录（可选，启用 BM25+Dense 混合检索）")
    parser.add_argument("--dense-device", default="cpu", help="Dense 查询编码设备")
    parser.add_argument("--preset", choices=["gemini", "magpie", "local_hf", "custom"], default="magpie")
    parser.add_argument("--model", default=None, help="Teacher 模型名（magpie 默认 auto/deepseek-v4.1-flash；local_hf 默认 Qwen/Qwen3-8B）")
    parser.add_argument("--load-in-4bit", action="store_true", help="local_hf 模式下启用 bitsandbytes 4-bit NF4 量化")
    parser.add_argument("--enable-thinking", choices=["auto", "true", "false"], default="auto", help="local_hf 模式下透传 enable_thinking")
    parser.add_argument(
        "--prefill-think",
        action="store_true",
        help="local_hf 采样时在 assistant 头部预填 `<think>\\n` 激发 Non-Thinking 基座输出显式思维链（仅用于 On-Policy RFT 采样）",
    )
    parser.add_argument(
        "--repair-unclosed-think",
        action="store_true",
        help="采样后清洗：对以 `<think>` 开头且含 `<tool_call>`/`<answer>` 但漏写 `</think>` 的轮次无损补全闭合标签（绝不用于评测）",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容接口地址（magpie 默认读 MAGPIE_BASE_URL）")
    parser.add_argument("--api-key-env", default=None, help="API Key 环境变量名（magpie 默认 MAGPIE_API_KEY）")
    parser.add_argument("--env-file", default=str(project_root / ".env"))
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="none", help="传给 extra_body.reasoning_effort（设 none 关闭）")
    parser.add_argument(
        "--merge-reasoning-content",
        action="store_true",
        help="若后端返回独立 reasoning_content 字段（如 DeepSeek 思考模型），自动合并为 <think>...</think>",
    )
    parser.add_argument(
        "--sft-tool-role",
        choices=["user", "tool"],
        default="user",
        help="导出 SFT JSONL 时工具观测角色（推荐 user，避免 Qwen3/LLaMA-Factory 二次嵌套 <tool_response>）",
    )
    parser.add_argument("--samples-per-task", type=int, default=2, help="每道题最多尝试采样次数 k")
    parser.add_argument("--stop-after-accepted", type=int, default=1, help="同题采满 N 条通过 RFT 轨迹即提前停止省额度")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=2, help="并发线程数（防触发 API RPM 限流）")
    parser.add_argument("--limit", type=int, default=None, help="仅采前 N 道题")
    parser.add_argument(
        "--recovery-probe-every",
        type=int,
        default=4,
        help="每 N 道题开启一次瞬态故障扰动（仅 tool_sandbox，0 表示关闭），自然诱发报错自恢复轨迹",
    )
    parser.add_argument("--transient-error-prob", type=float, default=0.35)
    parser.add_argument("--protocol-config", default=str(default_protocol))
    parser.add_argument("--output-dir", default=str(project_root / "data" / "processed" / "tool_sandbox_sft"))
    parser.add_argument("--resume", action="store_true", help="断点续跑：读取已有 raw_trajectories.jsonl 并跳过已达标题目")
    args = parser.parse_args()

    load_dotenv_file(args.env_file)
    base_url = ""
    api_key_env = "OPENAI_API_KEY"
    if args.preset == "local_hf":
        model_name = args.model or "Qwen/Qwen3-8B"
    elif args.preset == "magpie":
        model_name = args.model or os.environ.get("MAGPIE_MODEL", "auto/deepseek-v4.1-flash")
        base_url = args.base_url or os.environ.get("MAGPIE_BASE_URL", "")
        api_key_env = args.api_key_env or "MAGPIE_API_KEY"
        if not base_url:
            raise SystemExit(
                "[ERROR] 使用 --preset magpie 时请在 .env 中配置 MAGPIE_BASE_URL 或显式传 --base-url。"
            )
    elif args.preset == "gemini":
        model_name = args.model or "gemini-3.5-flash-lite"
        base_url = args.base_url or GEMINI_OPENAI_BASE_URL
        api_key_env = args.api_key_env or "GEMINI_API_KEY"
    else:
        model_name = args.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        api_key_env = args.api_key_env or "OPENAI_API_KEY"
    args.model = model_name

    tasks = load_tasks_from_jsonl(args.tasks)
    if args.limit is not None and args.limit > 0:
        tasks = tasks[: args.limit]

    reward_cfg = (
        RewardConfig.from_yaml(args.protocol_config)
        if args.protocol_config and Path(args.protocol_config).exists()
        else RewardConfig()
    )
    rft_cfg = RejectionSamplingConfig(max_kept_per_task=max(1, args.stop_after_accepted))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_trajectories.jsonl"

    existing_trajs: list[Trajectory] = []
    attempts_done: Counter[str] = Counter()
    accepted_done: Counter[str] = Counter()
    if args.resume and raw_path.exists():
        existing_trajs = _load_existing_raw(raw_path)
        if args.repair_unclosed_think:
            existing_trajs = [_repair_unclosed_think_in_trajectory(t, reward_cfg) for t in existing_trajs]
            with raw_path.open("w", encoding="utf-8") as rf:
                for t in existing_trajs:
                    rf.write(t.model_dump_json() + "\n")
        for t in existing_trajs:
            attempts_done[t.task_id] += 1
            ok, _ = passes_rejection_gate(t, config=rft_cfg, reward_config=reward_cfg)
            if ok:
                accepted_done[t.task_id] += 1
    elif not args.resume and raw_path.exists():
        raw_path.unlink()

    extra_body: dict[str, Any] = {}
    if args.reasoning_effort and args.reasoning_effort.lower() != "none":
        extra_body["reasoning_effort"] = args.reasoning_effort

    backend: Any
    if args.preset == "local_hf":
        thinking_flag = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
        backend = LocalTransformersBackend(
            LocalTransformersConfig(
                model=args.model,
                load_in_4bit=args.load_in_4bit,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stop=["<tool_response>"],
                enable_thinking=thinking_flag,
                prefill_assistant_prefix="<think>\n" if args.prefill_think else None,
                system_prompt_suffix=TEACHER_DISTILL_SUFFIX,
            )
        )
        # 本地单卡模型强制串行防显存争用
        args.concurrency = 1
    else:
        backend = OpenAICompatibleBackend(
            OpenAICompatibleConfig(
                model=args.model,
                base_url=base_url,
                api_key_env=api_key_env,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stop=["<tool_response>"],
                max_retries=5,
                retry_base_delay_sec=2.0,
                merge_reasoning_content=(args.merge_reasoning_content or args.preset == "magpie"),
                system_prompt_suffix=TEACHER_DISTILL_SUFFIX,
                extra_body=extra_body,
            )
        )

    shared_retriever: Any = None
    if args.env == "research" and args.corpus:
        docs = load_jsonl_corpus(args.corpus)
        bm25 = BM25Retriever(docs)
        if args.dense_index:
            dense = DenseVectorRetriever.load(args.dense_index, docs, device=args.dense_device)
            shared_retriever = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
        else:
            shared_retriever = bm25
    runner = AgentRunner(max_turns=args.max_turns, reward_config=reward_cfg)
    write_lock = threading.Lock()
    new_trajs: list[Trajectory] = []
    progress = {"done_tasks": 0, "accepted_new": 0, "errors": 0}

    def _collect_for_task(idx: int, task) -> None:
        tid = task.task_id
        already_acc = accepted_done[tid]
        already_att = attempts_done[tid]
        if already_acc >= args.stop_after_accepted or already_att >= args.samples_per_task:
            with write_lock:
                progress["done_tasks"] += 1
            return

        remaining = args.samples_per_task - already_att
        acc_now = already_acc
        for attempt_i in range(remaining):
            if acc_now >= args.stop_after_accepted:
                break
            env_kwargs: dict[str, Any] = {}
            if args.env == "research" and args.corpus:
                env_kwargs["corpus_path"] = args.corpus
            elif (
                args.env == "tool_sandbox"
                and args.recovery_probe_every > 0
                and (idx % args.recovery_probe_every == 0)
            ):
                env_kwargs["transient_error_prob"] = args.transient_error_prob
                env_kwargs["seed"] = 10000 + idx * 17 + attempt_i

            if args.env == "research" and shared_retriever is not None:
                env = ResearchEnv(retriever=shared_retriever)
            else:
                env = create_env(args.env, **env_kwargs)
            try:
                traj = runner.run_episode(env, task, backend)
            except Exception as exc:
                with write_lock:
                    progress["errors"] += 1
                    print(f"[WARN] {tid} attempt={attempt_i} 失败: {exc}", flush=True)
                continue
            finally:
                env.close()

            if args.repair_unclosed_think:
                traj = _repair_unclosed_think_in_trajectory(traj, reward_cfg)

            traj.metadata["teacher_model"] = args.model
            traj.metadata["sample_attempt"] = already_att + attempt_i
            if env_kwargs.get("transient_error_prob"):
                traj.metadata["recovery_probe"] = True

            ok, _ = passes_rejection_gate(traj, config=rft_cfg, reward_config=reward_cfg)
            line = traj.model_dump_json() + "\n"
            with write_lock:
                with raw_path.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                new_trajs.append(traj)
                if ok:
                    acc_now += 1
                    progress["accepted_new"] += 1

        with write_lock:
            progress["done_tasks"] += 1
            if progress["done_tasks"] % 10 == 0 or progress["done_tasks"] == len(tasks):
                st = backend.snapshot_stats()
                print(
                    f"[Progress] {progress['done_tasks']}/{len(tasks)} 题 | 新增通过={progress['accepted_new']} "
                    f"| API调用={st.num_calls} | 重试={st.num_retries} | Tokens={st.total_tokens}",
                    flush=True,
                )

    try:
        if args.concurrency <= 1:
            for idx, task in enumerate(tasks):
                _collect_for_task(idx, task)
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = [pool.submit(_collect_for_task, idx, task) for idx, task in enumerate(tasks)]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        stats_api = backend.snapshot_stats().model_dump()
        backend.close()

    all_raw = existing_trajs + new_trajs
    exports = build_sft_and_dpo_exports(
        all_raw,
        config=rft_cfg,
        reward_config=reward_cfg,
        sft_tool_role=args.sft_tool_role,
    )
    write_jsonl(exports["sft_curated"], out_dir / "sft_curated.jsonl")
    write_jsonl(exports["sft_unfiltered"], out_dir / "sft_unfiltered.jsonl")
    write_jsonl(exports["dpo_pairs"], out_dir / "dpo_pairs.jsonl")

    summary_payload = {
        "teacher_model": args.model,
        "env": args.env,
        "api_stats": stats_api,
        "dataset_stats": exports["stats"],
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=== 采样与拒绝采样导出完成 ===")
    print(json.dumps(summary_payload["dataset_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
