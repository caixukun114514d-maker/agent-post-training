from __future__ import annotations

import json
import re
from typing import Any

from .schema import ParseIssue, ParsedTurn, ToolCall, ToolResult, ToolSpec

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def render_system_prompt(
    domain_instruction: str,
    tools: list[ToolSpec],
    max_turns: int = 8,
) -> str:
    """生成对齐 Qwen2.5 的统一多轮 Agent 系统提示词。"""
    tool_blocks = [
        json.dumps(tool.to_openai_tool(), ensure_ascii=False)
        for tool in tools
    ]
    tools_text = "\n".join(tool_blocks) if tool_blocks else "（当前任务无可用外部工具）"

    return (
        "你是一个严谨的多轮工具调用与深度推理智能体。\n"
        f"{domain_instruction.strip()}\n\n"
        "## 可用工具列表（JSON Schema）\n"
        f"{tools_text}\n\n"
        "## 输出协议（必须严格遵守）\n"
        "1. 每一轮必须先在 `<think>...</think>` 中写出你的推理与计划。\n"
        "2. 需要调用工具时，紧跟在 `</think>` 后输出一个或多个 `<tool_call>` 块，格式如下：\n"
        "<tool_call>\n"
        '{"name": "tool_name", "arguments": {"param": "value"}}\n'
        "</tool_call>\n"
        "3. 工具执行结果会通过 `<tool_response>...</tool_response>` 返回；若某次调用报错，请先阅读报错信息，修正参数或改用合适工具后重试，禁止无意义重复完全相同的失败调用。\n"
        "4. 当你已获取足够信息并完成全部必要操作时，不要再调用工具，而是在 `</think>` 后用 `<answer>...</answer>` 给出清晰、准确的最终答复。\n"
        f"5. 最多允许进行 {max_turns} 轮交互，请高效规划步骤。"
    )


def format_tool_observation(
    results: list[ToolResult],
    max_chars: int = 2500,
) -> str:
    """将一轮中所有工具返回封装为统一 `<tool_response>` 观测文本，并做长度防爆截断。"""
    blocks: list[str] = []
    per_item_budget = max(300, max_chars // max(1, len(results)))

    for res in results:
        payload: dict[str, Any] = {
            "call_id": res.call_id,
            "name": res.name,
            "ok": res.ok,
            "content": _truncate_text(res.content, per_item_budget),
        }
        if res.error_code:
            payload["error_code"] = res.error_code
        blocks.append(
            "<tool_response>\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n</tool_response>"
        )

    joined = "\n".join(blocks)
    return _truncate_text(joined, max_chars)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "\n...[TRUNCATED]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


def make_call_signature(call: ToolCall) -> str:
    """构造稳定归一化签名，用于检测完全重复的冗余工具调用。"""
    normalized_args = json.dumps(
        call.arguments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{call.name}:{normalized_args}"


def parse_assistant_turn(
    text: str,
    turn_idx: int = 0,
    max_tool_calls: int = 3,
) -> ParsedTurn:
    """解析单轮助手输出，产出结构化动作与细粒度格式问题标签。"""
    raw = text or ""
    issues: list[ParseIssue] = []

    if not raw.strip():
        return ParsedTurn(raw_text=raw, issues=[ParseIssue.EMPTY_OUTPUT])

    think_match = _THINK_RE.search(raw)
    think_text: str | None = None
    if think_match is None:
        issues.append(ParseIssue.MISSING_THINK)
    else:
        think_text = think_match.group(1).strip()
        if not think_text:
            issues.append(ParseIssue.EMPTY_THINK)

    raw_tool_blocks = _TOOL_CALL_RE.findall(raw)
    tool_calls: list[ToolCall] = []

    if len(raw_tool_blocks) > max_tool_calls:
        issues.append(ParseIssue.TOO_MANY_TOOL_CALLS)

    for idx, block in enumerate(raw_tool_blocks[:max_tool_calls]):
        snippet = block.strip()
        try:
            obj = json.loads(snippet)
        except json.JSONDecodeError:
            issues.append(ParseIssue.INVALID_TOOL_JSON)
            continue

        if not isinstance(obj, dict):
            issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
            continue

        name = obj.get("name")
        arguments = obj.get("arguments", {})
        if isinstance(arguments, str):
            # 容错处理部分模型把 arguments 二次 JSON 序列化的情况，但记录结构警告
            try:
                parsed_args = json.loads(arguments)
                if isinstance(parsed_args, dict):
                    arguments = parsed_args
                    issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
                else:
                    issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
                    continue
            except json.JSONDecodeError:
                issues.append(ParseIssue.INVALID_TOOL_JSON)
                continue

        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
            continue

        tool_calls.append(
            ToolCall(
                call_id=f"t{turn_idx}_c{idx}",
                name=name.strip(),
                arguments=arguments,
                raw_text=snippet,
            )
        )

    answer_match = _ANSWER_RE.search(raw)
    answer_text: str | None = None
    if answer_match is not None:
        answer_text = answer_match.group(1).strip()
        if not answer_text:
            issues.append(ParseIssue.EMPTY_ANSWER)

    if len(raw_tool_blocks) > 0 and answer_match is not None:
        issues.append(ParseIssue.MIXED_TOOL_AND_ANSWER)

    if len(raw_tool_blocks) == 0 and answer_match is None:
        issues.append(ParseIssue.NO_ACTION_OR_ANSWER)

    # 去重保持顺序
    dedup_issues = list(dict.fromkeys(issues))
    return ParsedTurn(
        raw_text=raw,
        think=think_text,
        tool_calls=tool_calls,
        answer=answer_text,
        issues=dedup_issues,
    )
