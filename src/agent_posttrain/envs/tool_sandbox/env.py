from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from agent_posttrain.envs.base import BaseAgentEnv, TaskSpec
from agent_posttrain.protocol.schema import ToolCall, ToolResult, ToolSpec, VerificationResult

from .db import SandboxDatabase
from .tools import EcommerceToolkit


class ToolSandboxEnv(BaseAgentEnv):
    """环境 B：内存 SQLite 多轮工具调用与确定性终态验证沙箱。"""

    env_name = "tool_sandbox"
    domain = "multi_turn_tool_use"

    def __init__(
        self,
        enable_readonly_sql: bool = True,
        transient_error_prob: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= transient_error_prob <= 1.0:
            raise ValueError("transient_error_prob 必须在 [0.0, 1.0] 之间")
        self._toolkit = EcommerceToolkit(enable_readonly_sql=enable_readonly_sql)
        self._transient_error_prob = transient_error_prob
        self._seed = seed
        self._rng = random.Random(seed)
        self._db: SandboxDatabase | None = None
        self._current_task: TaskSpec | None = None

    def domain_instruction(self) -> str:
        return (
            "你正在电商售后与库存运营系统中执行多轮工具操作任务。\n"
            "原则：\n"
            "1. 在做任何写操作（改地址、取消订单、发券、建工单）前，必须先通过只读工具核实用户、订单与业务约束。\n"
            "2. 严格遵守会员限额和订单状态规则；若某工具返回业务报错或参数报错，请阅读报错信息并采取合规替代方案。\n"
            "3. 禁止修改与当前任务无关的用户或订单记录。"
        )

    def tools(self) -> list[ToolSpec]:
        return self._toolkit.specs()

    def reset(self, task: TaskSpec) -> str:
        if self._db is not None:
            self._db.close()
        self._db = SandboxDatabase()
        overrides = task.metadata.get("initial_sql_overrides", [])
        if overrides:
            self._db.apply_overrides(overrides)
        self._current_task = task
        if self._seed is not None:
            digest = hashlib.sha256(f"{self._seed}:{task.task_id}".encode("utf-8")).digest()
            self._rng = random.Random(int.from_bytes(digest[:8], "big"))
        else:
            self._rng = random.Random()
        return task.prompt

    def execute_tool(self, call: ToolCall) -> ToolResult:
        if self._db is None:
            raise RuntimeError("必须先调用 reset(task) 再执行工具")
        if self._transient_error_prob > 0.0 and self._rng.random() < self._transient_error_prob:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="TRANSIENT_SERVICE_UNAVAILABLE",
                content=json.dumps(
                    {"error": "下游业务服务瞬时超时，本次请求未生效，请直接重试该工具调用。"},
                    ensure_ascii=False,
                ),
            )
        return self._toolkit.execute(self._db, call)

    def verify(self, final_answer: str | None) -> VerificationResult:
        if self._db is None or self._current_task is None:
            raise RuntimeError("必须先调用 reset(task) 再调用 verify()")

        gt = self._current_task.ground_truth
        db_assertions: list[dict[str, Any]] = gt.get("db_assertions", [])
        allowed_tables: set[str] = set(gt.get("allowed_modified_tables", []))
        must_contain: list[str] = gt.get("answer_must_contain", [])

        checks: list[dict[str, Any]] = []
        passed_checks = 0
        total_checks = 0

        # 1. 校验数据库终态断言
        for item in db_assertions:
            total_checks += 1
            row = self._db.fetch_one(item["sql"])
            actual = next(iter(row.values())) if row else None
            expected = item["expected"]
            ok = _values_match(actual, expected)
            if ok:
                passed_checks += 1
            checks.append(
                {
                    "type": "db_assertion",
                    "name": item["name"],
                    "passed": ok,
                    "expected": expected,
                    "actual": actual,
                }
            )

        # 2. 校验无未授权副作用（防越权篡改无关表）
        diffs = self._db.diff_from_initial()
        modified_tables = set(diffs.keys())
        unexpected_tables = sorted(modified_tables - allowed_tables)
        total_checks += 1
        no_side_effect = len(unexpected_tables) == 0
        if no_side_effect:
            passed_checks += 1
        checks.append(
            {
                "type": "side_effect_guard",
                "name": "only_allowed_tables_modified",
                "passed": no_side_effect,
                "allowed_tables": sorted(allowed_tables),
                "unexpected_tables": unexpected_tables,
            }
        )

        # 3. 校验最终回答包含关键事实
        answer_text = (final_answer or "").lower()
        for token in must_contain:
            total_checks += 1
            ok = str(token).lower() in answer_text
            if ok:
                passed_checks += 1
            checks.append(
                {
                    "type": "answer_fact",
                    "name": f"contains:{token}",
                    "passed": ok,
                }
            )

        score = round(passed_checks / total_checks, 4) if total_checks > 0 else 1.0
        # 严格成功：全部数据库终态、无副作用、关键事实均通过
        success = passed_checks == total_checks and no_side_effect

        db_passed = sum(1 for c in checks if c["type"] == "db_assertion" and c["passed"])
        db_total = len(db_assertions)
        db_rate = round(db_passed / db_total, 4) if db_total > 0 else 1.0

        return VerificationResult(
            success=success,
            score=score,
            metrics={
                "pass_rate": score,
                "db_assertion_rate": db_rate,
                "no_side_effect": 1.0 if no_side_effect else 0.0,
            },
            details={
                "checks": checks,
                "modified_tables": sorted(modified_tables),
                "unexpected_tables": unexpected_tables,
            },
        )

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) < 1e-6
    return actual == expected
