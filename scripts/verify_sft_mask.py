"""
Day 11（闸门 2）真实 Tokenizer Token 级 Observation Loss Masking 验尸脚本。
默认加载学生模型 `Qwen/Qwen3-4B-Instruct-2507`（同样支持 `--model Qwen/Qwen2.5-3B-Instruct` 对比），
对 SFT JSONL / 原始轨迹 JSONL / 内置多轮自恢复样例逐 Token 执行 6 项硬断言验尸。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent_posttrain.envs import create_env
from agent_posttrain.envs.research import get_sample_research_tasks
from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
from agent_posttrain.harness import AgentRunner, ScriptedMockBackend, trajectory_to_messages
from agent_posttrain.harness.mask_autopsy import (
    autopsy_messages_chatml,
    autopsy_messages_hf_template,
    build_autopsy_report,
    inspect_special_tokens,
    render_autopsy_markdown,
)
from agent_posttrain.protocol.schema import Trajectory


def _build_builtin_sample_records() -> list[tuple[str, list[dict[str, Any]]]]:
    """构造 2 条自包含多轮轨迹（环境 B 报错自恢复 + 环境 A 多跳检索），便于零数据直接验尸。"""
    runner = AgentRunner(max_turns=6)
    records: list[tuple[str, list[dict[str, Any]]]] = []

    env_b = create_env("tool_sandbox")
    task_b = get_sample_tool_sandbox_tasks()[2]
    traj_b = runner.run_episode(
        env_b,
        task_b,
        ScriptedMockBackend(
            [
                "<think>先尝试发 80 元优惠券核验会员限额。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "物流延误"}}</tool_call>',
                "<think>触发 standard 会员 50 元上限，改发 50 元券并建 refund_escalation 工单跟进剩余 30 元。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "上限补偿"}}</tool_call>\n'
                '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "剩余30元差额升级"}}</tool_call>',
                "<think>所有校验与动作均已完成，回复用户。</think>\n"
                "<answer>已为您发放 50 元优惠券，剩余 30 元已创建升级工单 TKT-0001 跟进。</answer>",
            ]
        ),
    )
    env_b.close()
    records.append(("sample_tool_sandbox_recovery", trajectory_to_messages(traj_b, tool_role="tool")))

    env_a = create_env("research")
    task_a = get_sample_research_tasks()[2]
    traj_a = runner.run_episode(
        env_a,
        task_a,
        ScriptedMockBackend(
            [
                "<think>先检索 DeepSeek-R1 所用的强化学习算法。</think>\n"
                '<tool_call>{"name": "search", "arguments": {"query": "DeepSeek-R1 GRPO"}}</tool_call>',
                "<think>根据返回文档，GRPO 最早提出于 DeepSeekMath。</think>\n"
                "<answer>DeepSeekMath</answer>",
            ]
        ),
    )
    env_a.close()
    records.append(("sample_research_multihop", trajectory_to_messages(traj_a, tool_role="tool")))
    return records


def _load_records_from_jsonl(path: Path, limit: int) -> list[tuple[str, list[dict[str, Any]]]]:
    """自动识别 SFT records（含 messages 字段）或原始 Trajectory JSONL（含 steps 字段）。"""
    records: list[tuple[str, list[dict[str, Any]]]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(records) >= limit:
                break
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if "messages" in obj and isinstance(obj["messages"], list):
                sid = str(obj.get("task_id") or f"row_{idx}")
                records.append((sid, obj["messages"]))
            elif "steps" in obj:
                traj = Trajectory.model_validate(obj)
                if not traj.steps:
                    continue
                records.append((traj.task_id, trajectory_to_messages(traj, tool_role="tool")))
            else:
                raise ValueError(f"第 {idx + 1} 行既不含 `messages` 也不含 `steps`，无法识别格式。")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="真实 Qwen3 / Qwen2.5 Tokenizer 的 SFT Token 级 Observation Loss Masking 验尸工具"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="HuggingFace 模型或本地 Tokenizer 路径（支持 Qwen/Qwen3-4B-Instruct-2507 与 Qwen/Qwen2.5-3B-Instruct）",
    )
    parser.add_argument("--input", default=None, help="SFT JSONL 或原始 Trajectory JSONL 路径")
    parser.add_argument("--use-sample", action="store_true", help="使用内置双域多轮样例运行验尸")
    parser.add_argument("--limit", type=int, default=20, help="最多抽检前 N 条样本")
    parser.add_argument("--max-length", type=int, default=4096, help="训练 cutoff_len 截断阈值")
    parser.add_argument(
        "--mode",
        choices=["chatml_manual", "hf_template", "both"],
        default="both",
        help="验尸模式：chatml_manual / hf_template / both（默认双模式同时验尸）",
    )
    parser.add_argument(
        "--normalize-tool-role",
        choices=["user", "keep"],
        default="user",
        help="在 hf_template 模式下是否把 role='tool' 映射为 'user'（设 keep 可复现并捕获双重 <tool_response> 暗雷）",
    )
    parser.add_argument("--report-out", default=None, help="可选：保存 Markdown 验尸报告路径")
    parser.add_argument("--json-out", default=None, help="可选：保存 JSON 验尸明细路径")
    args = parser.parse_args()

    if not args.input and not args.use_sample:
        args.use_sample = True

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "[ERROR] 缺少 transformers 依赖，请先执行: uv sync --extra dev --extra eval --extra dense"
        ) from exc

    print(f"[Load] 加载真实 Tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    special_tokens = inspect_special_tokens(tokenizer)

    if args.input:
        records = _load_records_from_jsonl(Path(args.input), limit=args.limit)
        if not records:
            raise SystemExit(f"[ERROR] 输入文件未加载到任何有效样本: {args.input}")
    else:
        records = _build_builtin_sample_records()

    modes = ["chatml_manual", "hf_template"] if args.mode == "both" else [args.mode]
    all_reports = []
    markdown_blocks: list[str] = []
    overall_ok = True

    for m in modes:
        sample_results = []
        for sid, msgs in records:
            if m == "chatml_manual":
                res = autopsy_messages_chatml(
                    msgs,
                    tokenizer,
                    sample_id=sid,
                    max_length=args.max_length,
                    normalize_tool_role=args.normalize_tool_role,
                )
            else:
                res = autopsy_messages_hf_template(
                    msgs,
                    tokenizer,
                    sample_id=sid,
                    max_length=args.max_length,
                    normalize_tool_role=args.normalize_tool_role,
                )
            sample_results.append(res)

        report = build_autopsy_report(
            model_name=args.model,
            mode=m,
            max_length=args.max_length,
            normalize_tool_role=args.normalize_tool_role,
            special_tokens=special_tokens,
            samples=sample_results,
        )
        all_reports.append(report)
        if not report.all_passed:
            overall_ok = False
        md = render_autopsy_markdown(report)
        markdown_blocks.append(md)
        print(md, flush=True)

    if args.report_out:
        out_md = Path(args.report_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n---\n\n".join(markdown_blocks), encoding="utf-8")
        print(f"[Saved] Markdown 报告 -> {out_md}", flush=True)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.model_dump() for r in all_reports]
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Saved] JSON 明细 -> {out_json}", flush=True)

    if not overall_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
