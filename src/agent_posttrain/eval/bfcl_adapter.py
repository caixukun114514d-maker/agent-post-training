from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_posttrain.protocol.parser import parse_assistant_turn
from agent_posttrain.protocol.schema import ToolCall, ToolSpec


class BFCLCallExpectation(BaseModel):
    """单条 BFCL 期望函数调用（用于离线快速 AST 核验）。"""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class BFCLSample(BaseModel):
    """统一的 BFCL 样本表示（兼容单轮/多轮离线子集评测）。"""

    sample_id: str
    category: str = "multi_turn_base"
    prompt: str
    tools: list[ToolSpec] = Field(default_factory=list)
    expected_calls: list[BFCLCallExpectation] = Field(default_factory=list)


def parse_bfcl_python_call_string(call_str: str) -> BFCLCallExpectation:
    """
    解析 BFCL 标准调用字符串，例如：
    `cd(folder='document')` -> BFCLCallExpectation(name='cd', arguments={'folder': 'document'})
    """
    tree = ast.parse(call_str.strip(), mode="eval")
    if not isinstance(tree.body, ast.Call):
        raise ValueError(f"非法的函数调用表达式: {call_str}")

    func_node = tree.body.func
    if isinstance(func_node, ast.Name):
        func_name = func_node.id
    elif isinstance(func_node, ast.Attribute):
        parts: list[str] = []
        cur: ast.AST = func_node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        func_name = ".".join(reversed(parts))
    else:
        raise ValueError(f"不支持的函数名节点: {call_str}")

    args: dict[str, Any] = {}
    for kw in tree.body.keywords:
        if kw.arg is None:
            continue
        args[kw.arg] = ast.literal_eval(kw.value)
    return BFCLCallExpectation(name=func_name, arguments=args)


def _normalize_arg_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, list):
        return [_normalize_arg_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _normalize_arg_value(v) for k, v in val.items()}
    return val


def match_bfcl_tool_calls(
    predicted: list[ToolCall],
    expected: list[BFCLCallExpectation],
) -> tuple[bool, dict[str, Any]]:
    """
    对比模型预测的工具调用与 BFCL 期望调用（按函数名与关键字参数严格匹配，
    兼容数值类型 int/float 与字符串首尾空白）。
    """
    if len(predicted) != len(expected):
        return False, {
            "reason": "call_count_mismatch",
            "predicted_count": len(predicted),
            "expected_count": len(expected),
        }

    for idx, (pred, exp) in enumerate(zip(predicted, expected)):
        if pred.name != exp.name:
            return False, {
                "reason": "func_name_mismatch",
                "index": idx,
                "predicted": pred.name,
                "expected": exp.name,
            }
        for key, exp_val in exp.arguments.items():
            if key not in pred.arguments:
                return False, {
                    "reason": "missing_argument",
                    "index": idx,
                    "arg": key,
                }
            pred_norm = _normalize_arg_value(pred.arguments[key])
            exp_norm = _normalize_arg_value(exp_val)
            # BFCL 部分标准答案用列表表达多个等价合法取值
            if isinstance(exp_val, list) and not isinstance(pred.arguments[key], list):
                if pred_norm not in exp_norm:
                    return False, {
                        "reason": "arg_value_mismatch",
                        "index": idx,
                        "arg": key,
                        "predicted": pred_norm,
                        "expected_one_of": exp_norm,
                    }
            elif pred_norm != exp_norm:
                return False, {
                    "reason": "arg_value_mismatch",
                    "index": idx,
                    "arg": key,
                    "predicted": pred_norm,
                    "expected": exp_norm,
                }

    return True, {"reason": "matched", "matched_calls": len(expected)}


def evaluate_bfcl_response_text(raw_output: str, sample: BFCLSample) -> tuple[bool, dict[str, Any]]:
    """将统一协议 `<think>/<tool_call>` 输出解析后，与 BFCL 期望调用进行比对。"""
    parsed = parse_assistant_turn(raw_output, turn_idx=0, max_tool_calls=max(3, len(sample.expected_calls)))
    if not parsed.has_tool_calls:
        return False, {"reason": "no_tool_call_parsed", "issues": [i.value for i in parsed.issues]}
    return match_bfcl_tool_calls(parsed.tool_calls, sample.expected_calls)


def parse_bfcl_official_score_csv(csv_path: str | Path) -> dict[str, float]:
    """
    解析官方 `bfcl evaluate` 产出的 score CSV（如 `data_overall.csv` 或 `data_multi_turn.csv`），
    提取各指标列数值并入项目统一主表。
    """
    path = Path(csv_path)
    results: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col, val in row.items():
                if not col or val is None:
                    continue
                cleaned = val.strip().rstrip("%")
                if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
                    num = float(cleaned)
                    if val.strip().endswith("%"):
                        num = round(num / 100.0, 4)
                    results[col.strip()] = num
    return results


def build_bfcl_official_cli_commands(
    *,
    model_name: str,
    openai_base_url: str = "http://127.0.0.1:8000/v1",
    test_categories: str = "multi_turn_base,multi_turn_miss_func,multi_turn_miss_param",
) -> list[str]:
    """生成在 Colab / 云端对接官方 `bfcl-eval` 工具链的标准命令（免重写官方仿真环境）。"""
    return [
        "pip install -q bfcl-eval",
        f"export OPENAI_BASE_URL='{openai_base_url}'",
        "export OPENAI_API_KEY='EMPTY'",
        f"bfcl generate --model '{model_name}' --test-category '{test_categories}' --backend vllm --num-threads 4",
        f"bfcl evaluate --model '{model_name}' --test-category '{test_categories}'",
    ]


def get_sample_bfcl_ast_tasks() -> list[BFCLSample]:
    """内置轻量 BFCL 风格多工具调用样例（零下载本地冒烟与单测用）。"""
    return [
        BFCLSample(
            sample_id="bfcl_sample_01",
            category="multi_turn_base",
            prompt="Switch directory to 'reports' and list all files inside.",
            tools=[
                ToolSpec(
                    name="cd",
                    description="Change working directory.",
                    parameters={"type": "object", "properties": {"folder": {"type": "string"}}, "required": ["folder"]},
                ),
                ToolSpec(
                    name="ls",
                    description="List files in current directory.",
                    parameters={"type": "object", "properties": {"a": {"type": "boolean"}}},
                ),
            ],
            expected_calls=[
                parse_bfcl_python_call_string("cd(folder='reports')"),
                parse_bfcl_python_call_string("ls(a=True)"),
            ],
        ),
        BFCLSample(
            sample_id="bfcl_sample_02",
            category="multi_turn_base",
            prompt="Book a flight from SFO to JFK on 2026-08-15 for 2 passengers.",
            tools=[
                ToolSpec(
                    name="book_flight",
                    description="Book a flight ticket.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "origin": {"type": "string"},
                            "destination": {"type": "string"},
                            "date": {"type": "string"},
                            "passengers": {"type": "integer"},
                        },
                        "required": ["origin", "destination", "date", "passengers"],
                    },
                )
            ],
            expected_calls=[
                parse_bfcl_python_call_string(
                    "book_flight(origin='SFO', destination='JFK', date='2026-08-15', passengers=2)"
                )
            ],
        ),
    ]
