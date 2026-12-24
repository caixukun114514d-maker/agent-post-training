from __future__ import annotations

from agent_posttrain.envs import create_env
from agent_posttrain.envs.research import get_sample_research_tasks
from agent_posttrain.harness import (
    AgentRunner,
    ScriptedMockBackend,
    build_qwen_token_loss_mask,
    trajectory_to_sft_record,
)
from agent_posttrain.protocol import (
    ParseIssue,
    ToolCall,
    make_call_signature,
    parse_assistant_turn,
)


def test_parse_valid_multi_tool_calls() -> None:
    text = (
        "<think>先查两个实体。</think>\n"
        '<tool_call>\n{"name": "search", "arguments": {"query": "Qwen2.5", "top_k": 2}}\n</tool_call>\n'
        '<tool_call>\n{"name": "python_calc", "arguments": {"expression": "10 + 20"}}\n</tool_call>'
    )
    parsed = parse_assistant_turn(text, turn_idx=0)
    assert parsed.is_format_valid
    assert parsed.think == "先查两个实体。"
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[1].arguments == {"expression": "10 + 20"}
    assert not parsed.has_answer


def test_parse_diagnoses_format_violations() -> None:
    # 缺失 think + 非法 JSON
    bad1 = '<tool_call>{"name": "search", "arguments": {bad json}</tool_call>'
    p1 = parse_assistant_turn(bad1)
    assert not p1.is_format_valid
    assert ParseIssue.MISSING_THINK in p1.issues
    assert ParseIssue.INVALID_TOOL_JSON in p1.issues

    # 同一轮混用 tool_call 和 answer
    bad2 = (
        "<think>思考中</think>\n"
        '<tool_call>{"name": "search", "arguments": {"query": "a"}}</tool_call>\n'
        "<answer>提前回答</answer>"
    )
    p2 = parse_assistant_turn(bad2)
    assert ParseIssue.MIXED_TOOL_AND_ANSWER in p2.issues

    # 空输出
    p3 = parse_assistant_turn("   ")
    assert p3.issues == [ParseIssue.EMPTY_OUTPUT]


def test_make_call_signature_key_order_invariant() -> None:
    c1 = ToolCall(call_id="1", name="search", arguments={"query": "a", "top_k": 3})
    c2 = ToolCall(call_id="2", name="search", arguments={"top_k": 3, "query": "a"})
    assert make_call_signature(c1) == make_call_signature(c2)


def test_qwen_token_loss_mask_never_supervises_observations() -> None:
    env = create_env("research")
    task = get_sample_research_tasks()[2]
    mock = ScriptedMockBackend(
        [
            (
                "<think>查 DeepSeek-R1 使用的算法。</think>\n"
                '<tool_call>{"name": "search", "arguments": {"query": "DeepSeek-R1 GRPO"}}</tool_call>'
            ),
            (
                "<think>根据检索结果，GRPO 最早提出于 DeepSeekMath。</think>\n"
                "<answer>DeepSeekMath</answer>"
            ),
        ]
    )
    traj = AgentRunner(max_turns=4).run_episode(env, task, mock)
    env.close()

    # 单字符映射分词，可直接还原被监督文本并严格验证无泄漏
    input_ids, loss_mask = build_qwen_token_loss_mask(traj, lambda s: [ord(c) for c in s])
    assert len(input_ids) == len(loss_mask)

    supervised_text = "".join(chr(tok) for tok, m in zip(input_ids, loss_mask) if m == 1)
    unsupervised_text = "".join(chr(tok) for tok, m in zip(input_ids, loss_mask) if m == 0)

    # 严格确保 tool_response（Observation）和 user_prompt 绝不落入 loss_mask == 1
    assert "<tool_response>" not in supervised_text
    assert "<tool_response>" in unsupervised_text
    assert task.prompt not in supervised_text
    assert task.prompt in unsupervised_text

    # 严格确保每轮 assistant 输出均被监督
    for step in traj.steps:
        assert step.assistant_raw in supervised_text

    # SFT 导出结构核验
    rec = trajectory_to_sft_record(traj)
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert rec["success"] is True
