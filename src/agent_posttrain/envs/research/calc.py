from __future__ import annotations

import ast
import math
import operator
from datetime import date
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 100
_MAX_ABS_BASE_FOR_POW = 1e6


def _days_between(start_iso: str, end_iso: str) -> int:
    d1 = date.fromisoformat(start_iso)
    d2 = date.fromisoformat(end_iso)
    return (d2 - d1).days


def _pct_change(old: float, new: float) -> float:
    if old == 0:
        raise ZeroDivisionError("计算增长率时基准值 old 不能为 0")
    return ((new - old) / old) * 100.0


_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
    "days_between": _days_between,
    "pct_change": _pct_change,
}


class UnsafeExpressionError(ValueError):
    """表达式包含未授权语法、危险函数或超出数值安全限制。"""


def safe_eval_expression(expression: str) -> int | float | str:
    """
    基于 AST 白名单的安全计算器：
    - 支持基础算术、括号、白名单函数（round/sqrt/min/max/sum/pct_change/days_between）
    - 严禁属性访问、变量注入、import、lambda 及超大幂运算 DoS
    """
    expr = expression.strip()
    if not expr:
        raise UnsafeExpressionError("表达式不能为空")
    if len(expr) > 256:
        raise UnsafeExpressionError("表达式长度超过 256 字符上限")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"表达式语法错误: {exc.msg}") from exc

    result = _eval_node(tree.body)
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise UnsafeExpressionError("计算结果非法（NaN 或 Inf）")
        # 避免 0.30000000000000004 噪音
        if result.is_integer():
            return int(result)
        return round(result, 8)
    return result


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str)):
            return node.value
        raise UnsafeExpressionError(f"不支持的常量类型: {type(node.value).__name__}")

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(elt) for elt in node.elts]

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"不支持的一元运算符: {type(node.op).__name__}")
        val = _eval_node(node.operand)
        if not isinstance(val, (int, float)):
            raise UnsafeExpressionError("一元运算符仅支持数值")
        return op_fn(val)

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"不支持的二元运算符: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise UnsafeExpressionError("算术运算仅支持数值")
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT or abs(left) > _MAX_ABS_BASE_FOR_POW:
                raise UnsafeExpressionError("幂运算参数超出安全范围")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("除数不能为 0")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise UnsafeExpressionError("禁止属性调用或嵌套动态调用")
        fn_name = node.func.id
        fn = _SAFE_FUNCS.get(fn_name)
        if fn is None:
            raise UnsafeExpressionError(f"未授权函数: {fn_name}，允许函数: {sorted(_SAFE_FUNCS.keys())}")
        if node.keywords:
            raise UnsafeExpressionError("安全计算器仅支持位置参数调用")
        args = [_eval_node(arg) for arg in node.args]
        if fn_name == "pow" and len(args) >= 2:
            if abs(args[1]) > _MAX_EXPONENT or abs(args[0]) > _MAX_ABS_BASE_FOR_POW:
                raise UnsafeExpressionError("pow 参数超出安全范围")
        return fn(*args)

    raise UnsafeExpressionError(f"禁止的表达式节点类型: {type(node).__name__}")
