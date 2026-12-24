from __future__ import annotations

import re
from typing import Any

from agent_posttrain.harness.mask_autopsy import (
    autopsy_messages_chatml,
    autopsy_messages_hf_template,
    build_autopsy_report,
    inspect_special_tokens,
    render_autopsy_markdown,
)


class _FakeQwenTokenizer:
    """确定性轻量伪 Tokenizer，用于零网络验证验尸脚本的 6 项硬断言与双重嵌套捕获逻辑。"""

    SPECIALS = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ]

    def __init__(self, *, wrap_tool_role_in_template: bool = True) -> None:
        self._wrap_tool = wrap_tool_role_in_template
        self._token_to_id: dict[str, int] = {tok: 100000 + i for i, tok in enumerate(self.SPECIALS)}
        self._id_to_token: dict[int, str] = {v: k for k, v in self._token_to_id.items()}
        self._pattern = re.compile("|".join(re.escape(s) for s in self.SPECIALS))

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        pos = 0
        for m in self._pattern.finditer(text):
            if m.start() > pos:
                ids.extend(ord(ch) for ch in text[pos : m.start()])
            ids.append(self._token_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(ord(ch) for ch in text[pos:])
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in token_ids:
            if tid in self._id_to_token:
                if not skip_special_tokens:
                    parts.append(self._id_to_token[tid])
            else:
                parts.append(chr(tid))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "tool" and self._wrap_tool:
                # 真实还原 Qwen2.5/Qwen3 Jinja 模板对 role="tool" 自动包裹 <tool_response> 的行为
                parts.append(
                    f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


def _sample_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a helpful tool-using assistant."},
        {"role": "user", "content": "请帮我查询并取消订单 ORD-5001。"},
        {
            "role": "assistant",
            "content": '<think>先查询订单状态。</think>\n<tool_call>{"name": "get_order_detail", "arguments": {"order_id": "ORD-5001"}}</tool_call>',
        },
        {
            "role": "tool",
            "content": '<tool_response>\n{"ok": true, "order_id": "ORD-5001", "status": "paid", "total_amount": 900.0}\n</tool_response>',
        },
        {
            "role": "assistant",
            "content": "<think>状态为 paid，可直接取消并回复。</think>\n<answer>已完成订单 ORD-5001 取消，退款 900 元。</answer>",
        },
    ]


def test_autopsy_passes_in_chatml_and_normalized_hf_template() -> None:
    tok = _FakeQwenTokenizer(wrap_tool_role_in_template=True)
    msgs = _sample_messages()

    res_manual = autopsy_messages_chatml(msgs, tok, sample_id="s1", max_length=4096)
    assert res_manual.passed, res_manual.failures
    assert res_manual.supervised_segment_count == 2
    assert all(seg.ends_with_im_end for seg in res_manual.segments)

    # 当 normalize_tool_role="user" 时，HF 模板不会二次包裹 <tool_response>，6 项硬断言全通过
    res_hf_ok = autopsy_messages_hf_template(
        msgs, tok, sample_id="s1", max_length=4096, normalize_tool_role="user"
    )
    assert res_hf_ok.passed, res_hf_ok.failures
    assert res_hf_ok.checks["no_double_tool_response"] is True
    assert res_hf_ok.checks["no_observation_leakage"] is True

    report = build_autopsy_report(
        model_name="fake-qwen3",
        mode="hf_template",
        max_length=4096,
        normalize_tool_role="user",
        special_tokens=inspect_special_tokens(tok),
        samples=[res_hf_ok],
    )
    md = render_autopsy_markdown(report)
    assert "✅ PASS" in md
    assert "<|im_end|>" in md


def test_autopsy_catches_double_tool_response_trap_when_keeping_tool_role() -> None:
    tok = _FakeQwenTokenizer(wrap_tool_role_in_template=True)
    msgs = _sample_messages()

    # 故意保留 role="tool"，真实复现暗雷 3（双重 <tool_response> 嵌套），验尸必须 FAIL！
    res_bad = autopsy_messages_hf_template(
        msgs, tok, sample_id="trap_double_tag", max_length=4096, normalize_tool_role="keep"
    )
    assert not res_bad.passed
    assert res_bad.checks["no_double_tool_response"] is False


def test_autopsy_catches_truncation_tear() -> None:
    tok = _FakeQwenTokenizer(wrap_tool_role_in_template=True)
    msgs = _sample_messages()

    # 故意设极小的 max_length 触发截断撕裂，验尸必须 FAIL！
    res_trunc = autopsy_messages_chatml(msgs, tok, sample_id="trap_trunc", max_length=120)
    assert not res_trunc.passed
    assert res_trunc.truncated is True
    assert res_trunc.checks["no_truncation_tear"] is False
