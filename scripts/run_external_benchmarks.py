"""权威外部基准与通用能力防遗忘（Alignment Tax）一键评测脚本。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from agent_posttrain.backends import (
    LocalTransformersBackend,
    LocalTransformersConfig,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
)
from agent_posttrain.eval import (
    GSM8KSample,
    build_bfcl_official_cli_commands,
    evaluate_bfcl_response_text,
    get_sample_bfcl_ast_tasks,
    get_sample_gsm8k_tasks,
    get_sample_ifeval_tasks,
    parse_gsm8k_gold_answer,
    verify_gsm8k_answer,
    verify_ifeval_constraints,
)
from agent_posttrain.harness import ModelBackend
from agent_posttrain.protocol.parser import render_system_prompt


class _ExternalMockBackend:
    """本地零算力冒烟用 Mock 后端。"""

    def generate(self, messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"]
        if "notebooks" in prompt:
            return "<think>50 - 4*7 = 22</think>\n<answer>22</answer>"
        if "train travels" in prompt:
            return "<think>65*3 + 50*2 = 295</think>\n<answer>295</answer>"
        if "JSON" in prompt:
            return '{"topic": "post-training", "bullets": ["SFT", "GRPO"]}'
        if "GRPO" in prompt:
            return "- 提升多轮规划\n- 通过 GRPO 强化泛化\n- 抑制重复工具调用"
        if "reports" in prompt:
            return (
                "<think>先切换目录再列出文件。</think>\n"
                '<tool_call>{"name": "cd", "arguments": {"folder": "reports"}}</tool_call>\n'
                '<tool_call>{"name": "ls", "arguments": {"a": true}}</tool_call>'
            )
        return (
            "<think>调用订票工具。</think>\n"
            '<tool_call>{"name": "book_flight", "arguments": {"origin": "SFO", "destination": "JFK", "date": "2026-08-15", "passengers": 2}}</tool_call>'
        )


def _load_gsm8k_samples(source: str, limit: int) -> list[GSM8KSample]:
    if source == "sample":
        return get_sample_gsm8k_tasks()[:limit]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("加载完整 HuggingFace GSM8K 需要安装：uv sync --extra eval") from exc

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items: list[GSM8KSample] = []
    for idx, row in enumerate(ds):
        if len(items) >= limit:
            break
        items.append(
            GSM8KSample(
                sample_id=f"gsm8k_test_{idx + 1:04d}",
                question=str(row["question"]),
                ground_truth_number=parse_gsm8k_gold_answer(str(row["answer"])),
            )
        )
    return items


def _generate_all(
    model: Any,
    messages_list: list[list[dict[str, str]]],
    *,
    batch_size: int,
    label: str,
) -> list[str]:
    if not messages_list:
        return []
    use_batched = batch_size > 1 and callable(getattr(model, "generate_batch", None))
    if not use_batched:
        return [model.generate(msgs) for msgs in messages_list]

    outputs: list[str] = []
    t0 = time.perf_counter()
    total = len(messages_list)
    for start in range(0, total, batch_size):
        chunk = messages_list[start : start + batch_size]
        chunk_out = model.generate_batch(chunk)
        if len(chunk_out) != len(chunk):
            raise RuntimeError(
                f"generate_batch 返回数量不匹配：期望 {len(chunk)}，实际 {len(chunk_out)}"
            )
        outputs.extend(chunk_out)
        if total > batch_size:
            print(
                f"  [External:{label}] {len(outputs)}/{total} done | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    return outputs


def run_external_benchmark(
    *,
    benchmark: str,
    model: ModelBackend,
    model_name: str,
    output_dir: str | Path,
    source: str = "sample",
    limit: int = 100,
    batch_size: int = 1,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    if benchmark == "gsm8k":
        samples = _load_gsm8k_samples(source, limit)
        prompts = [
            [
                {
                    "role": "system",
                    "content": "Solve the math problem step by step and put the final numeric answer inside <answer>...</answer>.",
                },
                {"role": "user", "content": s.question},
            ]
            for s in samples
        ]
        raws = _generate_all(model, prompts, batch_size=batch_size, label="GSM8K")
        for s, raw in zip(samples, raws):
            ok, pred = verify_gsm8k_answer(raw, s.ground_truth_number)
            records.append(
                {
                    "sample_id": s.sample_id,
                    "passed": ok,
                    "gold": s.ground_truth_number,
                    "predicted": pred,
                    "raw_output": raw,
                }
            )
    elif benchmark == "ifeval":
        samples_if = get_sample_ifeval_tasks()[:limit]
        prompts = [[{"role": "user", "content": s.prompt}] for s in samples_if]
        raws = _generate_all(model, prompts, batch_size=batch_size, label="IFEval")
        for s, raw in zip(samples_if, raws):
            ok, detail = verify_ifeval_constraints(raw, s.constraints)
            records.append(
                {
                    "sample_id": s.sample_id,
                    "passed": ok,
                    "checks": detail,
                    "raw_output": raw,
                }
            )
    elif benchmark == "bfcl_ast":
        samples_bf = get_sample_bfcl_ast_tasks()[:limit]
        prompts = [
            [
                {
                    "role": "system",
                    "content": render_system_prompt(
                        domain_instruction="根据用户意图选择最准确的工具与参数完成调用。",
                        tools=s.tools,
                        max_turns=3,
                    ),
                },
                {"role": "user", "content": s.prompt},
            ]
            for s in samples_bf
        ]
        raws = _generate_all(model, prompts, batch_size=batch_size, label="BFCL-AST")
        for s, raw in zip(samples_bf, raws):
            ok, detail = evaluate_bfcl_response_text(raw, s)
            records.append(
                {
                    "sample_id": s.sample_id,
                    "category": s.category,
                    "passed": ok,
                    "detail": detail,
                    "raw_output": raw,
                }
            )
    else:
        raise ValueError(f"不支持的外部基准: {benchmark}")

    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    acc = round(passed / total, 4) if total > 0 else 0.0
    summary = {
        "benchmark": benchmark,
        "model_name": model_name,
        "source": source,
        "total": total,
        "passed": passed,
        "accuracy": acc,
    }
    (out_dir / f"{benchmark}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / f"{benchmark}_details.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="外部权威基准（BFCL v3 / GSM8K / IFEval）回归评测脚本")
    parser.add_argument(
        "--benchmark",
        choices=["gsm8k", "ifeval", "bfcl_ast", "bfcl_cli_guide"],
        required=True,
    )
    parser.add_argument("--source", choices=["sample", "hf"], default="sample", help="数据来源（本地样例或 HF 完整集）")
    parser.add_argument("--backend", choices=["openai", "local_hf", "mock"], default="openai")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", default=str(project_root / "outputs" / "eval" / "external"))
    args = parser.parse_args()

    if args.benchmark == "bfcl_cli_guide":
        cmds = build_bfcl_official_cli_commands(model_name=args.model, openai_base_url=args.base_url)
        print("=== 官方 BFCL v3 Multi-Turn 云端/Colab 一键评测命令 ===")
        for c in cmds:
            print(c)
        return

    backend_to_close: Any = None
    model: ModelBackend
    model_label = args.model
    if args.backend == "mock":
        model = _ExternalMockBackend()
    elif args.backend == "local_hf":
        backend_to_close = LocalTransformersBackend(
            LocalTransformersConfig(
                model=args.model,
                adapter_path=args.adapter_path,
                load_in_4bit=args.load_in_4bit,
                temperature=0.0,
                max_tokens=768,
                stop=["<tool_response>"],
            )
        )
        model = backend_to_close
        if args.adapter_path:
            model_label = f"{args.model}+lora({Path(args.adapter_path).name})"
    else:
        backend_to_close = OpenAICompatibleBackend(
            OpenAICompatibleConfig(
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                temperature=0.0,
            )
        )
        model = backend_to_close

    try:
        summary = run_external_benchmark(
            benchmark=args.benchmark,
            model=model,
            model_name=model_label,
            output_dir=args.output_dir,
            source=args.source,
            limit=args.limit,
            batch_size=args.batch_size,
        )
    finally:
        if backend_to_close is not None:
            backend_to_close.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
