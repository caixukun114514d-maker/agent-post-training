from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from agent_posttrain.backends import (
    LocalTransformersBackend,
    LocalTransformersConfig,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
)
from agent_posttrain.data import load_dotenv_file
from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    get_sample_research_tasks,
    load_jsonl_corpus,
)
from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
from agent_posttrain.eval import load_tasks_from_jsonl, run_evaluation
from agent_posttrain.harness import ModelBackend
from agent_posttrain.rewards import RewardConfig


class _DummyBaselineMock:
    """本地零算力命令行冒烟用兜底 Mock，每道题直接输出固定格式回答。"""

    def generate(self, messages: list[dict[str, str]]) -> str:
        return "<think>本地命令行冒烟模式，直接输出占位回答。</think>\n<answer>mock_answer</answer>"


def _resolve_tasks(env_name: str, tasks_path: str | None, limit: int | None):
    if tasks_path:
        tasks = load_tasks_from_jsonl(tasks_path)
    elif env_name == "research":
        tasks = get_sample_research_tasks()
    elif env_name == "tool_sandbox":
        tasks = get_sample_tool_sandbox_tasks()
    else:
        raise ValueError(f"暂不支持默认样例任务的环境: {env_name}")
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    return tasks


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_protocol = project_root / "configs" / "protocol.yaml"

    parser = argparse.ArgumentParser(description="多轮 Agent 后训练统一 5 维自动评测脚本")
    parser.add_argument("--env", choices=["research", "tool_sandbox"], required=True, help="目标评测环境")
    parser.add_argument("--tasks", default=None, help="任务 JSONL 路径（留空则使用内置样例任务）")
    parser.add_argument("--corpus", default=None, help="环境 A 语料 JSONL 路径（可选）")
    parser.add_argument("--dense-index", default=None, help="环境 A FAISS 稠密索引目录（传入则启用 BM25+Dense RRF 混合检索）")
    parser.add_argument("--dense-device", default="cpu", help="Dense 查询编码设备（本地同时跑大模型时建议 cpu 留足显存）")
    parser.add_argument("--backend", choices=["openai", "local_hf", "mock"], default="openai", help="模型后端类型")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="模型名称")
    parser.add_argument("--adapter-path", default=None, help="local_hf 模式下可选挂载的 PEFT LoRA Adapter 目录")
    parser.add_argument("--load-in-4bit", action="store_true", help="local_hf 模式下启用 bitsandbytes 4-bit NF4 量化")
    parser.add_argument("--enable-thinking", choices=["auto", "true", "false"], default="auto", help="local_hf 模式下是否透传 enable_thinking")
    parser.add_argument("--base-url", default="https://api.openai.com/v1", help="OpenAI 兼容推理接口 Base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="读取 API Key 的环境变量名")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（基线主表建议 0.0）")
    parser.add_argument("--max-tokens", type=int, default=1024, help="单轮最大生成 Token 数")
    parser.add_argument("--stop", action="append", default=None, help="自定义停止词（可多次传入）")
    parser.add_argument("--protocol-config", default=str(default_protocol), help="protocol.yaml 路径")
    parser.add_argument("--max-turns", type=int, default=8, help="单题最大多轮交互上限")
    parser.add_argument("--concurrency", type=int, default=1, help="并发评测线程数")
    parser.add_argument("--limit", type=int, default=None, help="仅评测前 N 题（快速冒烟用）")
    parser.add_argument("--split", default="dev", help="报告中展示的数据切分标签")
    parser.add_argument("--output-dir", default=str(project_root / "outputs" / "eval" / "latest"), help="产物输出目录")
    parser.add_argument("--resume", action="store_true", help="断点续跑：跳过 output-dir 中已完成的 task_id")
    parser.add_argument("--env-file", default=str(project_root / ".env"), help="可选 .env 文件路径")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="可选传给 extra_body.reasoning_effort（如 Gemini 2.5 Flash 设 low 节省思考 Token）",
    )
    args = parser.parse_args()
    load_dotenv_file(args.env_file)

    tasks = _resolve_tasks(args.env, args.tasks, args.limit)
    reward_cfg = (
        RewardConfig.from_yaml(args.protocol_config)
        if args.protocol_config and Path(args.protocol_config).exists()
        else RewardConfig()
    )

    env_kwargs: dict[str, Any] = {}
    if args.env == "research":
        if args.dense_index and args.corpus:
            docs = load_jsonl_corpus(args.corpus)
            bm25 = BM25Retriever(docs)
            dense = DenseVectorRetriever.load(args.dense_index, docs, device=args.dense_device)
            env_kwargs["retriever"] = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
        elif args.corpus:
            env_kwargs["corpus_path"] = args.corpus

    backend_to_close: Any = None
    backend_stats_fn = None
    model: ModelBackend
    if args.backend == "mock":
        model = _DummyBaselineMock()
        model_label = f"mock:{args.model}"
    elif args.backend == "local_hf":
        thinking_flag = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
        lcfg = LocalTransformersConfig(
            model=args.model,
            adapter_path=args.adapter_path,
            load_in_4bit=args.load_in_4bit,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=args.stop or ["<tool_response>"],
            enable_thinking=thinking_flag,
        )
        backend_to_close = LocalTransformersBackend(lcfg)
        model = backend_to_close
        model_label = f"{args.model}+lora({Path(args.adapter_path).name})" if args.adapter_path else args.model
        backend_stats_fn = lambda: backend_to_close.snapshot_stats().model_dump()
    else:
        extra_body = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        cfg = OpenAICompatibleConfig(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=args.stop,
            extra_body=extra_body,
        )
        backend_to_close = OpenAICompatibleBackend(cfg)
        model = backend_to_close
        model_label = args.model
        backend_stats_fn = lambda: backend_to_close.snapshot_stats().model_dump()

    try:
        summary, _ = run_evaluation(
            env_name=args.env,
            tasks=tasks,
            model=model,
            output_dir=args.output_dir,
            env_kwargs=env_kwargs,
            max_turns=args.max_turns,
            reward_config=reward_cfg,
            concurrency=args.concurrency,
            resume=args.resume,
            model_name=model_label,
            split=args.split,
            backend_stats_fn=backend_stats_fn,
        )
    finally:
        if backend_to_close is not None:
            backend_to_close.close()

    print(
        f"评测完成 | model={summary.model_name} | env={summary.env_name} | "
        f"tasks={summary.total_tasks} | Pass@1={summary.pass_at_1 * 100:.2f}% | "
        f"AvgScore={summary.avg_score:.4f} | AvgReward={summary.avg_reward:.4f}"
    )
    print(f"报告路径: {Path(args.output_dir) / 'report.md'}")


if __name__ == "__main__":
    main()
