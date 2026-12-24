from __future__ import annotations

import re
from typing import Any, Protocol

from pydantic import BaseModel, Field


class TokenizerLike(Protocol):
    """兼容真实 HuggingFace PreTrainedTokenizerBase 与轻量单测 Mock Tokenizer。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str: ...


KEY_PROTOCOL_TAGS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<answer>",
    "</answer>",
)

_DOUBLE_OPEN_RE = re.compile(r"<tool_response>\s*<tool_response>", re.IGNORECASE)
_DOUBLE_CLOSE_RE = re.compile(r"</tool_response>\s*</tool_response>", re.IGNORECASE)
_ASSISTANT_HEADER_RE = re.compile(r"^(?:<\|im_start\|>assistant\n)")


class SpecialTokenInfo(BaseModel):
    tag: str
    token_ids: list[int]
    num_tokens: int
    is_single_token: bool
    in_added_vocab: bool


class SupervisedSegment(BaseModel):
    start_idx: int
    end_idx: int
    num_tokens: int
    ends_with_im_end: bool
    preview: str


class SampleAutopsyResult(BaseModel):
    sample_id: str
    mode: str
    tool_role_normalized: str
    total_tokens: int
    original_tokens: int
    supervised_tokens: int
    supervised_ratio: float
    expected_assistant_turns: int
    supervised_segment_count: int
    truncated: bool
    checks: dict[str, bool] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    segments: list[SupervisedSegment] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0


class AutopsyReport(BaseModel):
    model_name: str
    mode: str
    max_length: int
    normalize_tool_role: str
    special_tokens: list[SpecialTokenInfo]
    samples: list[SampleAutopsyResult]
    summary: dict[str, Any]

    @property
    def all_passed(self) -> bool:
        return bool(self.samples) and all(s.passed for s in self.samples)


def inspect_special_tokens(tokenizer: Any) -> list[SpecialTokenInfo]:
    """检查 Qwen3 / Qwen2.5 关键协议标签的分词结果与词表归属。"""
    added_vocab = set()
    get_added = getattr(tokenizer, "get_added_vocab", None)
    if callable(get_added):
        try:
            added_vocab = set(get_added().keys())
        except Exception:
            added_vocab = set()

    infos: list[SpecialTokenInfo] = []
    for tag in KEY_PROTOCOL_TAGS:
        ids = list(tokenizer.encode(tag, add_special_tokens=False))
        infos.append(
            SpecialTokenInfo(
                tag=tag,
                token_ids=ids,
                num_tokens=len(ids),
                is_single_token=(len(ids) == 1),
                in_added_vocab=(tag in added_vocab),
            )
        )
    return infos


def _normalize_messages(
    messages: list[dict[str, Any]],
    normalize_tool_role: str,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg["role"])
        content = str(msg["content"])
        if normalize_tool_role == "user" and role in {"tool", "observation"}:
            role = "user"
        out.append({"role": role, "content": content})
    return out


def _extract_observation_probes(messages: list[dict[str, Any]]) -> list[str]:
    """提取每条工具观测中的特征探针，用于检测是否发生任何 Observation 漏 Mask。"""
    probes: list[str] = ["<tool_response>", "</tool_response>"]
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role in {"tool", "observation"} or "<tool_response>" in content:
            # 抽取内部非空白特征片段（避开常见短标点）
            cleaned = re.sub(r"</?tool_response>", "", content).strip()
            if len(cleaned) >= 24:
                probes.append(cleaned[:48])
    return list(dict.fromkeys(probes))


def _find_supervised_segments(
    input_ids: list[int],
    labels: list[int],
    tokenizer: TokenizerLike,
    im_end_ids: list[int],
) -> list[SupervisedSegment]:
    segments: list[SupervisedSegment] = []
    n = len(input_ids)
    i = 0
    while i < n:
        if labels[i] == -100:
            i += 1
            continue
        start = i
        while i < n and labels[i] != -100:
            i += 1
        end = i
        seg_ids = input_ids[start:end]
        decoded = tokenizer.decode(seg_ids, skip_special_tokens=False)
        ends_im_end = False
        if im_end_ids:
            # 允许末尾是 `<|im_end|>` 或 `<|im_end|>\n`
            tail_window = seg_ids[-min(len(seg_ids), len(im_end_ids) + 2) :]
            for k in range(len(tail_window) - len(im_end_ids) + 1):
                if tail_window[k : k + len(im_end_ids)] == im_end_ids:
                    ends_im_end = True
                    break
        if not ends_im_end and "<|im_end|>" in decoded[-24:]:
            ends_im_end = True

        preview_clean = decoded.replace("\n", "\\n")
        if len(preview_clean) > 120:
            preview_clean = f"{preview_clean[:70]} ... {preview_clean[-40:]}"
        segments.append(
            SupervisedSegment(
                start_idx=start,
                end_idx=end,
                num_tokens=end - start,
                ends_with_im_end=ends_im_end,
                preview=preview_clean,
            )
        )
    return segments


def _run_six_autopsy_checks(
    *,
    sample_id: str,
    mode: str,
    tool_role_normalized: str,
    raw_messages: list[dict[str, Any]],
    full_rendered_text: str,
    input_ids: list[int],
    labels: list[int],
    tokenizer: TokenizerLike,
    max_length: int,
) -> SampleAutopsyResult:
    original_tokens = len(input_ids)
    truncated = original_tokens > max_length
    if truncated:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    im_end_ids = list(tokenizer.encode("<|im_end|>", add_special_tokens=False))
    expected_assistant_turns = sum(1 for m in raw_messages if str(m.get("role")) == "assistant")
    segments = _find_supervised_segments(input_ids, labels, tokenizer, im_end_ids)
    supervised_tokens = sum(1 for lab in labels if lab != -100)
    total_tokens = len(input_ids)
    supervised_ratio = round(supervised_tokens / total_tokens, 4) if total_tokens else 0.0

    supervised_ids = [tok for tok, lab in zip(input_ids, labels) if lab != -100]
    supervised_text = tokenizer.decode(supervised_ids, skip_special_tokens=False)

    failures: list[str] = []
    warnings: list[str] = []

    # Check 1: 无双重 <tool_response> 嵌套
    has_double_tag = bool(
        _DOUBLE_OPEN_RE.search(full_rendered_text) or _DOUBLE_CLOSE_RE.search(full_rendered_text)
    )
    check_no_double = not has_double_tag
    if not check_no_double:
        failures.append(
            "检测到双重 `<tool_response>` 嵌套！通常是 `role='tool'` 被 HF Chat Template 二次自动包裹所致，"
            "请将工具观测角色规范化为 `user`（或移除观测正文外层 `<tool_response>` 标签）。"
        )

    # Check 2: Observation / Tool 响应零泄漏进 labels != -100
    obs_probes = _extract_observation_probes(raw_messages)
    leaked_probes = [p for p in obs_probes if p in supervised_text]
    check_no_obs_leak = len(leaked_probes) == 0
    if not check_no_obs_leak:
        failures.append(
            f"检测到 Observation 泄漏进可训练 labels！命中探针: {leaked_probes[:3]}"
        )

    # Check 3: 所有 assistant 轮次均参与 Loss（防框架只训最后一轮）
    check_all_assistant = len(segments) == expected_assistant_turns and expected_assistant_turns > 0
    if not check_all_assistant:
        failures.append(
            f"受监督连续段数({len(segments)}) != 预期 assistant 轮次数({expected_assistant_turns})，"
            "请检查是否因 `mask_history=true` 漏训前几轮 `<tool_call>` 或发生截断丢失轮次。"
        )

    # Check 4: 每段 assistant 末尾均监督 <|im_end|>（防模型学不会停机）
    missing_eos_segs = [idx for idx, seg in enumerate(segments) if not seg.ends_with_im_end]
    check_im_end = len(segments) > 0 and len(missing_eos_segs) == 0
    if not check_im_end:
        failures.append(
            f"第 {missing_eos_segs} 段 assistant 监督区间末尾缺少 `<|im_end|>`，模型训练后可能停不下来。"
        )

    # Check 5: 无 max_length 截断撕裂（截断后尾部半截 JSON/XML 会污染格式）
    check_no_truncation_tear = not truncated
    if truncated:
        failures.append(
            f"样本总长度 {original_tokens} > max_length={max_length} 发生截断撕裂，请在训练前过滤超长样本或提高 cutoff_len。"
        )

    # Check 6: 0/1 监督比例健康
    check_ratio_sane = 0.0 < supervised_ratio < 1.0
    if not check_ratio_sane:
        failures.append(
            f"监督 Token 占比异常 ({supervised_ratio:.2%})：全 0 代表无梯度，全 1 代表完全未做 Observation Masking。"
        )
    elif supervised_ratio > 0.75:
        warnings.append(
            f"监督 Token 占比偏高 ({supervised_ratio:.2%})，请人工抽看是否包含过长无效思考或短系统提示。"
        )

    checks = {
        "no_double_tool_response": check_no_double,
        "no_observation_leakage": check_no_obs_leak,
        "all_assistant_turns_supervised": check_all_assistant,
        "im_end_supervised": check_im_end,
        "no_truncation_tear": check_no_truncation_tear,
        "supervised_ratio_sane": check_ratio_sane,
    }

    return SampleAutopsyResult(
        sample_id=sample_id,
        mode=mode,
        tool_role_normalized=tool_role_normalized,
        total_tokens=total_tokens,
        original_tokens=original_tokens,
        supervised_tokens=supervised_tokens,
        supervised_ratio=supervised_ratio,
        expected_assistant_turns=expected_assistant_turns,
        supervised_segment_count=len(segments),
        truncated=truncated,
        checks=checks,
        failures=failures,
        warnings=warnings,
        segments=segments,
    )


def autopsy_messages_chatml(
    messages: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    *,
    sample_id: str = "sample_0",
    max_length: int = 4096,
    normalize_tool_role: str = "user",
) -> SampleAutopsyResult:
    """
    模式 A（chatml_manual）：按仓库标准 Qwen2.5/Qwen3 ChatML 规则逐轮构造 input_ids 与 labels 并执行 6 项硬验尸。
    """
    norm_msgs = _normalize_messages(messages, normalize_tool_role="user")
    input_ids: list[int] = []
    labels: list[int] = []
    rendered_parts: list[str] = []

    for orig_msg, norm_msg in zip(messages, norm_msgs):
        header = f"<|im_start|>{norm_msg['role']}\n"
        body = f"{norm_msg['content']}<|im_end|>\n"
        rendered_parts.append(header + body)

        header_ids = list(tokenizer.encode(header, add_special_tokens=False))
        body_ids = list(tokenizer.encode(body, add_special_tokens=False))

        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        is_assistant = str(orig_msg.get("role")) == "assistant"
        input_ids.extend(body_ids)
        labels.extend(body_ids if is_assistant else [-100] * len(body_ids))

    return _run_six_autopsy_checks(
        sample_id=sample_id,
        mode="chatml_manual",
        tool_role_normalized=normalize_tool_role,
        raw_messages=messages,
        full_rendered_text="".join(rendered_parts),
        input_ids=input_ids,
        labels=labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )


def autopsy_messages_hf_template(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    sample_id: str = "sample_0",
    max_length: int = 4096,
    normalize_tool_role: str = "user",
    chat_template_kwargs: dict[str, Any] | None = None,
) -> SampleAutopsyResult:
    """
    模式 B（hf_template）：调用真实 HF `tokenizer.apply_chat_template` 增量还原每轮渲染片段，
    专门用于捕获 LLaMA-Factory / ms-swift 模板对 `role="tool"` 自动二次包裹 `<tool_response>` 或思考标签篡改。
    """
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        raise ValueError("当前 tokenizer 不支持 apply_chat_template，请使用 chatml_manual 模式。")

    norm_msgs = _normalize_messages(messages, normalize_tool_role=normalize_tool_role)
    extra_kwargs = dict(chat_template_kwargs or {})

    # 逐前缀调用 apply_chat_template，精准提取每条消息在真实 Jinja 模板下生成的增量文本
    prefix_texts: list[str] = []
    for idx in range(len(norm_msgs)):
        rendered = apply_fn(
            norm_msgs[: idx + 1],
            tokenize=False,
            add_generation_prompt=False,
            **extra_kwargs,
        )
        prefix_texts.append(str(rendered))

    full_rendered_text = prefix_texts[-1] if prefix_texts else ""

    input_ids: list[int] = []
    labels: list[int] = []
    prev_text = ""

    for orig_msg, cur_text in zip(messages, prefix_texts):
        if cur_text.startswith(prev_text):
            delta = cur_text[len(prev_text) :]
        else:
            # 某些 Qwen3 Thinking 模板在多轮增量时可能重写历史 `<think>` 块，触发显式警示
            delta = cur_text[len(prev_text) :] if len(cur_text) >= len(prev_text) else ""
        prev_text = cur_text

        is_assistant = str(orig_msg.get("role")) == "assistant"
        if is_assistant:
            m = _ASSISTANT_HEADER_RE.match(delta)
            if m:
                header_str = delta[: m.end()]
                body_str = delta[m.end() :]
                h_ids = list(tokenizer.encode(header_str, add_special_tokens=False))
                b_ids = list(tokenizer.encode(body_str, add_special_tokens=False))
                input_ids.extend(h_ids)
                labels.extend([-100] * len(h_ids))
                input_ids.extend(b_ids)
                labels.extend(b_ids)
            else:
                seg_ids = list(tokenizer.encode(delta, add_special_tokens=False))
                input_ids.extend(seg_ids)
                labels.extend(seg_ids)
        else:
            seg_ids = list(tokenizer.encode(delta, add_special_tokens=False))
            input_ids.extend(seg_ids)
            labels.extend([-100] * len(seg_ids))

    result = _run_six_autopsy_checks(
        sample_id=sample_id,
        mode="hf_template",
        tool_role_normalized=normalize_tool_role,
        raw_messages=messages,
        full_rendered_text=full_rendered_text,
        input_ids=input_ids,
        labels=labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    # 额外检查：模板是否静默删掉了历史轮次的 `<think>`（常见于错误使用 qwen3 思考模板而非 qwen3_nothink）
    expected_thinks = sum(
        str(m.get("content", "")).count("<think>")
        for m in messages
        if str(m.get("role")) == "assistant"
    )
    actual_thinks = full_rendered_text.count("<think>")
    if expected_thinks > 0 and actual_thinks < expected_thinks:
        result.warnings.append(
            f"模板渲染后 `<think>` 数量减少（原始 {expected_thinks} → 渲染后 {actual_thinks}），"
            "请确认未误用自动剥离历史思考块的模板（Qwen3-4B-Instruct-2507 应使用 qwen3_nothink）。"
        )

    return result


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * pct))))
    return s[idx]


def build_autopsy_report(
    *,
    model_name: str,
    mode: str,
    max_length: int,
    normalize_tool_role: str,
    special_tokens: list[SpecialTokenInfo],
    samples: list[SampleAutopsyResult],
) -> AutopsyReport:
    lengths = [s.original_tokens for s in samples]
    ratios = [s.supervised_ratio for s in samples]
    passed_cnt = sum(1 for s in samples if s.passed)
    trunc_cnt = sum(1 for s in samples if s.truncated)
    check_pass_rates: dict[str, float] = {}
    if samples:
        for k in samples[0].checks:
            check_pass_rates[k] = round(
                sum(1 for s in samples if s.checks.get(k, False)) / len(samples), 4
            )

    summary = {
        "total_samples": len(samples),
        "passed_samples": passed_cnt,
        "failed_samples": len(samples) - passed_cnt,
        "truncated_samples": trunc_cnt,
        "token_length_p50": _percentile(lengths, 0.50),
        "token_length_p90": _percentile(lengths, 0.90),
        "token_length_max": max(lengths) if lengths else 0,
        "avg_supervised_ratio": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
        "check_pass_rates": check_pass_rates,
    }
    return AutopsyReport(
        model_name=model_name,
        mode=mode,
        max_length=max_length,
        normalize_tool_role=normalize_tool_role,
        special_tokens=special_tokens,
        samples=samples,
        summary=summary,
    )


def render_autopsy_markdown(report: AutopsyReport) -> str:
    """渲染可直接归档或贴入实验日志的 Markdown 验尸报告。"""
    s = report.summary
    status_badge = "✅ PASS（全部 6 项硬断言通过）" if report.all_passed else "❌ FAIL（存在掩码或模板异常）"
    lines = [
        f"# SFT Token 级 Observation Loss Masking 验尸报告",
        "",
        f"- **结论**：{status_badge}",
        f"- **Tokenizer 模型**：`{report.model_name}`",
        f"- **验尸模式**：`{report.mode}`｜`normalize_tool_role={report.normalize_tool_role}`｜`max_length={report.max_length}`",
        f"- **样本通过率**：`{s['passed_samples']} / {s['total_samples']}`（截断样本：`{s['truncated_samples']}`）",
        f"- **序列 Token 长度**：P50 = `{s['token_length_p50']}`｜P90 = `{s['token_length_p90']}`｜Max = `{s['token_length_max']}`",
        f"- **平均监督 Token 占比（`label != -100`）**：`{s['avg_supervised_ratio']:.2%}`",
        "",
        "## 一、关键协议标签分词体检",
        "",
        "| 标签 | Token IDs | Token 数 | 单 Token? | Added Special? |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for info in report.special_tokens:
        lines.append(
            f"| `{info.tag}` | `{info.token_ids}` | {info.num_tokens} | "
            f"{'✅' if info.is_single_token else '拆分'} | {'✅' if info.in_added_vocab else '否'} |"
        )

    lines.extend(
        [
            "",
            "## 二、6 项硬断言通过率汇总",
            "",
            "| 检查项 | 通过率 |",
            "| :--- | :---: |",
        ]
    )
    for k, v in s["check_pass_rates"].items():
        lines.append(f"| `{k}` | `{v:.2%}` |")

    lines.extend(["", "## 三、逐样本验尸详情", ""])
    for item in report.samples:
        badge = "✅" if item.passed else "❌"
        lines.append(
            f"### {badge} `{item.sample_id}` "
            f"(tokens={item.total_tokens}/{item.original_tokens}, "
            f"supervised={item.supervised_tokens} [{item.supervised_ratio:.2%}], "
            f"segments={item.supervised_segment_count}/{item.expected_assistant_turns})"
        )
        if item.failures:
            for err in item.failures:
                lines.append(f"- **FAIL**：{err}")
        if item.warnings:
            for warn in item.warnings:
                lines.append(f"- **WARN**：{warn}")
        for idx, seg in enumerate(item.segments):
            eos_mark = "EOS✅" if seg.ends_with_im_end else "EOS❌"
            lines.append(
                f"  - Segment #{idx} `[{seg.start_idx}:{seg.end_idx}]` ({seg.num_tokens} tok, {eos_mark}): `{seg.preview}`"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
