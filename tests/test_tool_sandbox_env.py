from __future__ import annotations

import json

from agent_posttrain.envs.tool_sandbox import ToolSandboxEnv, get_sample_tool_sandbox_tasks
from agent_posttrain.protocol import ToolCall


def test_sqlite_sandbox_isolation_and_cancel_refund() -> None:
    env = ToolSandboxEnv()
    tasks = get_sample_tool_sandbox_tasks()
    env.reset(tasks[0])  # ops_cancel_refund_01

    # 取消 ORD-5001 应回滚库存 10 -> 12 且退回余额 120 -> 1020
    res = env.execute_tool(
        ToolCall(
            call_id="c1",
            name="cancel_order",
            arguments={"order_id": "ORD-5001", "reason": "型号选错"},
        )
    )
    assert res.ok
    data = json.loads(res.content)
    assert data["refund_amount"] == 900.0
    assert data["product_stock_after"] == 12
    assert data["user_balance_after"] == 1020.0

    ver = env.verify("已为您取消订单 ORD-5001，退款 900 元已退回余额，商品最新库存为 12 件。")
    assert ver.success
    assert ver.score == 1.0

    # 再次 reset 必须彻底恢复数据库初始状态
    env.reset(tasks[0])
    inv = env.execute_tool(ToolCall(call_id="c2", name="check_inventory", arguments={"product_id": "P2001"}))
    assert json.loads(inv.content)["stock"] == 10
    env.close()


def test_business_rule_errors_and_sql_injection_guard() -> None:
    env = ToolSandboxEnv()
    tasks = get_sample_tool_sandbox_tasks()
    env.reset(tasks[1])  # ops_shipped_address_ticket_02

    # 已发货订单 ORD-5003 不允许改地址
    r1 = env.execute_tool(
        ToolCall(
            call_id="c1",
            name="update_order_address",
            arguments={"order_id": "ORD-5003", "new_address": "北京市朝阳区望京SOHO T1"},
        )
    )
    assert not r1.ok
    assert r1.error_code == "BUSINESS_RULE_VIOLATION"

    # standard 会员 U1002 发 80 元券超限
    r2 = env.execute_tool(
        ToolCall(
            call_id="c2",
            name="issue_coupon",
            arguments={"user_id": "U1002", "amount": 80, "reason": "补偿"},
        )
    )
    assert not r2.ok
    assert r2.error_code == "POLICY_LIMIT_EXCEEDED"

    # 只读 SQL 必须拦截写操作与多语句
    for bad_sql in [
        "DELETE FROM orders",
        "SELECT * FROM orders; DROP TABLE users",
        "PRAGMA table_info(users)",
    ]:
        r_sql = env.execute_tool(ToolCall(call_id="c3", name="query_readonly_sql", arguments={"sql": bad_sql}))
        assert not r_sql.ok
        assert r_sql.error_code == "SQL_POLICY_VIOLATION"

    env.close()


def test_side_effect_guard_rejects_unauthorized_table_mutation() -> None:
    env = ToolSandboxEnv()
    tasks = get_sample_tool_sandbox_tasks()
    env.reset(tasks[4])  # ops_sql_audit_05（严禁修改任何表）

    # 查询正确，但误发了一张优惠券造成未授权副作用
    env.execute_tool(
        ToolCall(
            call_id="c1",
            name="issue_coupon",
            arguments={"user_id": "U1001", "amount": 10, "reason": "误操作"},
        )
    )
    ver = env.verify("paid 订单总金额为 1440 元，低库存商品为 P2002 和 P2003。")
    assert not ver.success
    assert ver.metrics["no_side_effect"] == 0.0
    assert "coupons" in ver.details["unexpected_tables"]
    env.close()


def test_transient_error_injection_is_deterministic_and_side_effect_free() -> None:
    tasks = get_sample_tool_sandbox_tasks()
    env = ToolSandboxEnv(transient_error_prob=1.0, seed=42)
    env.reset(tasks[0])

    res = env.execute_tool(
        ToolCall(
            call_id="c1",
            name="cancel_order",
            arguments={"order_id": "ORD-5001", "reason": "型号选错"},
        )
    )
    assert not res.ok
    assert res.error_code == "TRANSIENT_SERVICE_UNAVAILABLE"

    # 瞬态报错不得对数据库产生半截副作用
    ver = env.verify("暂未完成")
    assert ver.details["modified_tables"] == []
    env.close()
