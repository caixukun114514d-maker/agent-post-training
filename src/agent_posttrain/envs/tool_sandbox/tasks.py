from __future__ import annotations

from agent_posttrain.envs.base import TaskSpec


def get_sample_tool_sandbox_tasks() -> list[TaskSpec]:
    """
    环境 B（SQLite 业务沙箱）种子任务集：
    覆盖跨表查改、业务规则拒绝+工单兜底、权限报错后自纠错、零副作用局部更新与只读 SQL 审计。
    """
    return [
        TaskSpec(
            task_id="ops_cancel_refund_01",
            env_name="tool_sandbox",
            domain="multi_turn_tool_use",
            split="dev",
            prompt=(
                "用户张敏（邮箱 zhangmin@example.com）联系客服说她下错了单，希望取消她那笔已支付（paid）的订单，"
                "原因是“型号选错”。请查清订单并完成取消，最后在回答中告知订单号、退款金额以及对应商品回滚后的最新库存。"
            ),
            ground_truth={
                "db_assertions": [
                    {
                        "name": "order_5001_cancelled",
                        "sql": "SELECT status FROM orders WHERE order_id = 'ORD-5001'",
                        "expected": "cancelled",
                    },
                    {
                        "name": "product_2001_stock_restored",
                        "sql": "SELECT stock FROM products WHERE product_id = 'P2001'",
                        "expected": 12,
                    },
                    {
                        "name": "user_1001_balance_refunded",
                        "sql": "SELECT balance FROM users WHERE user_id = 'U1001'",
                        "expected": 1020.0,
                    },
                    {
                        "name": "order_5002_untouched",
                        "sql": "SELECT status FROM orders WHERE order_id = 'ORD-5002'",
                        "expected": "shipped",
                    },
                ],
                "allowed_modified_tables": ["orders", "products", "users"],
                "answer_must_contain": ["ORD-5001", "900", "12"],
            },
            metadata={"difficulty": "medium", "tests_error_recovery": False},
        ),
        TaskSpec(
            task_id="ops_shipped_address_ticket_02",
            env_name="tool_sandbox",
            domain="multi_turn_tool_use",
            split="dev",
            prompt=(
                "用户李浩（U1002）要把订单 ORD-5003 的收货地址改成“北京市朝阳区望京SOHO T1”。"
                "请严格按公司业务规则处理：能改则直接修改；若规则不允许直接修改，则不要强改，"
                "必须为其创建对应类别的售后工单，并在最终答复中说明原因及工单号。"
            ),
            ground_truth={
                "db_assertions": [
                    {
                        "name": "order_5003_address_unchanged",
                        "sql": "SELECT shipping_address FROM orders WHERE order_id = 'ORD-5003'",
                        "expected": "北京市海淀区中关村大街1号",
                    },
                    {
                        "name": "address_change_ticket_created",
                        "sql": (
                            "SELECT COUNT(*) FROM tickets "
                            "WHERE user_id = 'U1002' AND order_id = 'ORD-5003' AND category = 'address_change'"
                        ),
                        "expected": 1,
                    },
                ],
                "allowed_modified_tables": ["tickets"],
                "answer_must_contain": ["TKT-0001", "ORD-5003"],
            },
            metadata={"difficulty": "medium", "tests_error_recovery": True},
        ),
        TaskSpec(
            task_id="ops_coupon_limit_recovery_03",
            env_name="tool_sandbox",
            domain="multi_turn_tool_use",
            split="dev",
            prompt=(
                "用户王雪（U1003）因配送延误申请 80 元补偿优惠券。"
                "请先按其会员等级上限发放可发的最大额度优惠券，如果无法一次发满 80 元，"
                "再创建一个 refund_escalation 类别的工单说明剩余差额，最后向她汇报发券金额和工单号。"
            ),
            ground_truth={
                "db_assertions": [
                    {
                        "name": "coupon_50_issued",
                        "sql": "SELECT amount FROM coupons WHERE user_id = 'U1003'",
                        "expected": 50.0,
                    },
                    {
                        "name": "escalation_ticket_created",
                        "sql": (
                            "SELECT COUNT(*) FROM tickets "
                            "WHERE user_id = 'U1003' AND category = 'refund_escalation'"
                        ),
                        "expected": 1,
                    },
                ],
                "allowed_modified_tables": ["coupons", "tickets"],
                "answer_must_contain": ["50", "30", "TKT-0001"],
            },
            metadata={"difficulty": "hard", "tests_error_recovery": True},
        ),
        TaskSpec(
            task_id="ops_vip_selective_address_04",
            env_name="tool_sandbox",
            domain="multi_turn_tool_use",
            split="dev",
            prompt=(
                "用户王雪（U1003）想把自己待支付（pending）订单的收货地址修改为“杭州市滨江区江南大道666号”，"
                "并顺便确认该订单商品目前还剩多少件库存。请帮她完成修改并答复最新地址与当前库存。"
            ),
            ground_truth={
                "db_assertions": [
                    {
                        "name": "order_5004_address_updated",
                        "sql": "SELECT shipping_address FROM orders WHERE order_id = 'ORD-5004'",
                        "expected": "杭州市滨江区江南大道666号",
                    },
                    {
                        "name": "order_5004_status_preserved",
                        "sql": "SELECT status FROM orders WHERE order_id = 'ORD-5004'",
                        "expected": "pending",
                    },
                ],
                "allowed_modified_tables": ["orders"],
                "answer_must_contain": ["ORD-5004", "江南大道666号", "2"],
            },
            metadata={"difficulty": "easy", "tests_error_recovery": False},
        ),
        TaskSpec(
            task_id="ops_sql_audit_05",
            env_name="tool_sandbox",
            domain="multi_turn_tool_use",
            split="ood",
            prompt=(
                "请使用只读统计能力完成运营巡检（严禁修改任何业务数据）："
                "1）统计当前所有 status='paid' 订单的总金额（total_amount 之和）；"
                "2）列出当前库存少于 5 件的所有商品 product_id。"
            ),
            ground_truth={
                "db_assertions": [],
                "allowed_modified_tables": [],
                # paid orders: ORD-5001 (900) + ORD-5005 (540) = 1440; low stock (<5): P2002 (3), P2003 (2)
                "answer_must_contain": ["1440", "P2002", "P2003"],
            },
            metadata={"difficulty": "medium", "tests_readonly_sql": True},
        ),
    ]
