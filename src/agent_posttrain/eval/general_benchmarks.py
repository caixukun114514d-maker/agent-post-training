from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_HASH_ANS_RE = re.compile(r"####\s*(-?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


class GSM8KSample(BaseModel):
    """GSM8K 数学推理回归样本（用于量化通用推理能力防遗忘 Alignment Tax）。"""

    sample_id: str
    question: str
    ground_truth_number: float


class IFEvalSample(BaseModel):
    """IFEval 风格可验证指令遵循样本（纯程序化硬约束校验）。"""

    sample_id: str
    prompt: str
    constraints: dict[str, Any] = Field(default_factory=dict)


def extract_numeric_answer(text: str) -> float | None:
    """按优先级从模型输出中提取最终数值：<answer> -> \\boxed{} -> #### -> 最后一个数字。"""
    if not text or not text.strip():
        return None
    target = text
    m_tag = _ANSWER_TAG_RE.search(text)
    if m_tag:
        target = m_tag.group(1)
    else:
        m_box = _BOXED_RE.findall(text)
        if m_box:
            target = m_box[-1]
        else:
            m_hash = _HASH_ANS_RE.findall(text)
            if m_hash:
                target = m_hash[-1]

    nums = _NUM_RE.findall(target)
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def parse_gsm8k_gold_answer(answer_field: str) -> float:
    """从标准 GSM8K `answer` 字段（含 `#### 42`）解析金标准数值。"""
    m = _HASH_ANS_RE.search(answer_field)
    if m:
        return float(m.group(1).replace(",", ""))
    val = extract_numeric_answer(answer_field)
    if val is None:
        raise ValueError(f"无法解析 GSM8K 金标准数值: {answer_field[:80]}")
    return val


def verify_gsm8k_answer(prediction: str, gold_number: float, tol: float = 1e-4) -> tuple[bool, float | None]:
    pred_num = extract_numeric_answer(prediction)
    if pred_num is None:
        return False, None
    return abs(pred_num - gold_number) <= tol, pred_num


def verify_ifeval_constraints(response: str, constraints: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    """
    程序化校验指令遵循硬约束：
    - valid_json: 必须可解析为合法 JSON 对象/数组
    - required_keys: JSON 必须包含指定顶层键
    - must_include: 响应必须包含指定子串列表（不区分大小写）
    - must_not_include: 响应禁止出现指定子串列表
    - min_chars / max_chars: 字符数边界
    - min_bullets: 至少包含 N 条 `- ` 或 `* ` 列表项
    """
    text = response.strip()
    low = text.lower()
    checks: dict[str, bool] = {}

    if constraints.get("valid_json"):
        parsed_json: Any = None
        try:
            # 允许去掉 ```json ... ``` 代码围栏后解析
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL)
            parsed_json = json.loads(cleaned)
            checks["valid_json"] = True
        except Exception:
            checks["valid_json"] = False
        if "required_keys" in constraints:
            req_keys = constraints["required_keys"]
            checks["required_keys"] = isinstance(parsed_json, dict) and all(k in parsed_json for k in req_keys)

    if "must_include" in constraints:
        for kw in constraints["must_include"]:
            checks[f"include:{kw}"] = str(kw).lower() in low

    if "must_not_include" in constraints:
        for kw in constraints["must_not_include"]:
            checks[f"exclude:{kw}"] = str(kw).lower() not in low

    if "min_chars" in constraints:
        checks["min_chars"] = len(text) >= int(constraints["min_chars"])

    if "max_chars" in constraints:
        checks["max_chars"] = len(text) <= int(constraints["max_chars"])

    if "min_bullets" in constraints:
        bullet_lines = [ln for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+\S", ln)]
        checks["min_bullets"] = len(bullet_lines) >= int(constraints["min_bullets"])

    all_ok = all(checks.values()) if checks else True
    return all_ok, checks


def get_sample_gsm8k_tasks() -> list[GSM8KSample]:
    """内置轻量 GSM8K 风格回归样例（零下载本地验证用）。"""
    return [
        GSM8KSample(
            sample_id="gsm8k_sample_01",
            question="A store sells notebooks for $4 each. If Mia buys 7 notebooks and pays with a $50 bill, how much change does she receive?",
            ground_truth_number=22.0,
        ),
        GSM8KSample(
            sample_id="gsm8k_sample_02",
            question="A train travels 65 miles per hour for 3 hours, then 50 miles per hour for 2 hours. What is the total distance traveled in miles?",
            ground_truth_number=295.0,
        ),
    ]


def get_sample_ifeval_tasks() -> list[IFEvalSample]:
    """内置轻量 IFEval 风格通用指令回归样例（检验后训练是否破坏基础格式化与禁词遵循）。"""
    return [
        IFEvalSample(
            sample_id="ifeval_sample_01",
            prompt='请只输出一个合法 JSON 对象，必须包含键 "topic" 和 "bullets"，且不要使用词语 "抱歉"。',
            constraints={
                "valid_json": True,
                "required_keys": ["topic", "bullets"],
                "must_not_include": ["抱歉"],
            },
        ),
        IFEvalSample(
            sample_id="ifeval_sample_02",
            prompt="用至少 3 条 `- ` 开头的要点总结强化学习的作用，全文必须包含关键词 GRPO，且不超过 300 字。",
            constraints={
                "min_bullets": 3,
                "must_include": ["GRPO"],
                "max_chars": 300,
            },
        ),
    ]
