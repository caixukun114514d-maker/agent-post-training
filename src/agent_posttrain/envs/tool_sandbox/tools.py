from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agent_posttrain.protocol.schema import ToolCall, ToolResult, ToolSpec

from .db import SandboxDatabase

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|pragma|attach|detach|vacuum|reindex)\b",
    re.IGNORECASE,
)


class GetUserArgs(BaseModel):
    user_id: str | None = None
    email: str | None = None


class ListUserOrdersArgs(BaseModel):
    user_id: str = Field(..., min_length=1)
    status: Literal["pending", "paid", "shipped", "delivered", "cancelled"] | None = None


class OrderIdArgs(BaseModel):
    order_id: str = Field(..., min_length=1)


class ProductIdArgs(BaseModel):
    product_id: str = Field(..., min_length=1)


class UpdateOrderAddressArgs(BaseModel):
    order_id: str = Field(..., min_length=1)
    new_address: str = Field(..., min_length=4)


class CancelOrderArgs(BaseModel):
    order_id: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=2)


class IssueCouponArgs(BaseModel):
    user_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    reason: str = Field(..., min_length=2)


class CreateSupportTicketArgs(BaseModel):
    user_id: str = Field(..., min_length=1)
    order_id: str | None = None
    category: Literal["address_change", "refund_escalation", "inventory_issue", "general"]
    summary: str = Field(..., min_length=4)


class ReadonlySqlArgs(BaseModel):
    sql: str = Field(..., min_length=6)


class EcommerceToolkit:
    """面向电商售后与库存运营的 9 个结构化工具（含严格 Schema 校验与业务规则报错）。"""

    def __init__(self, enable_readonly_sql: bool = True) -> None:
        self._enable_readonly_sql = enable_readonly_sql

    def specs(self) -> list[ToolSpec]:
        items = [
            ToolSpec(
                name="get_user",
                description="按 user_id 或 email 查询用户档案、会员等级（standard/gold）与账户余额。",
                parameters={
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string", "description": "用户 ID，如 U1001"},
                        "email": {"type": "string", "description": "用户邮箱"},
                    },
                },
            ),
            ToolSpec(
                name="list_user_orders",
                description="列出指定用户的订单列表，可按状态（pending/paid/shipped/delivered/cancelled）过滤。",
                parameters={
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string", "description": "用户 ID"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "paid", "shipped", "delivered", "cancelled"],
                        },
                    },
                    "required": ["user_id"],
                },
            ),
            ToolSpec(
                name="get_order_detail",
                description="按 order_id 查询单个订单的完整信息及关联商品名称。",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "订单号，如 ORD-5001"}
                    },
                    "required": ["order_id"],
                },
            ),
            ToolSpec(
                name="check_inventory",
                description="按 product_id 查询商品价格与当前可用库存。",
                parameters={
                    "type": "object",
                    "properties": {
                        "product_id": {"type": "string", "description": "商品 ID，如 P2001"}
                    },
                    "required": ["product_id"],
                },
            ),
            ToolSpec(
                name="update_order_address",
                description="修改订单收货地址。业务规则：仅 pending 或 paid 状态订单允许直接改址，已发货订单需改建 address_change 工单。",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "new_address": {"type": "string", "description": "新收货地址（至少 4 个字符）"},
                    },
                    "required": ["order_id", "new_address"],
                },
            ),
            ToolSpec(
                name="cancel_order",
                description="取消订单并自动回滚商品库存；若订单为 paid 状态，同步将订单金额退回用户账户余额。仅 pending/paid 可取消。",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "reason": {"type": "string", "description": "取消原因"},
                    },
                    "required": ["order_id", "reason"],
                },
            ),
            ToolSpec(
                name="issue_coupon",
                description="为用户发放补偿优惠券。业务规则：standard 会员单张上限 50 元，gold 会员单张上限 100 元。",
                parameters={
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "amount": {"type": "number", "description": "优惠券金额（元，大于 0）"},
                        "reason": {"type": "string", "description": "发放原因"},
                    },
                    "required": ["user_id", "amount", "reason"],
                },
            ),
            ToolSpec(
                name="create_support_ticket",
                description="创建人工售后工单，用于处理超权限补偿、已发货改址或异常升级。",
                parameters={
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "order_id": {"type": "string", "description": "可选关联订单号"},
                        "category": {
                            "type": "string",
                            "enum": ["address_change", "refund_escalation", "inventory_issue", "general"],
                        },
                        "summary": {"type": "string", "description": "工单处理摘要"},
                    },
                    "required": ["user_id", "category", "summary"],
                },
            ),
        ]
        if self._enable_readonly_sql:
            items.append(
                ToolSpec(
                    name="query_readonly_sql",
                    description="在沙箱 SQLite 上执行单条只读 SELECT 查询（表：users, products, orders, coupons, tickets），用于汇总统计或审计。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "sql": {"type": "string", "description": "只读 SELECT SQL 语句"}
                        },
                        "required": ["sql"],
                    },
                )
            )
        return items

    def execute(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        handlers = {
            "get_user": self._get_user,
            "list_user_orders": self._list_user_orders,
            "get_order_detail": self._get_order_detail,
            "check_inventory": self._check_inventory,
            "update_order_address": self._update_order_address,
            "cancel_order": self._cancel_order,
            "issue_coupon": self._issue_coupon,
            "create_support_ticket": self._create_support_ticket,
        }
        if self._enable_readonly_sql:
            handlers["query_readonly_sql"] = self._query_readonly_sql

        handler = handlers.get(call.name)
        if handler is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="UNKNOWN_TOOL",
                content=f"未知工具 '{call.name}'。可用工具: {', '.join(sorted(handlers.keys()))}。",
            )

        try:
            return handler(db, call)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(x) for x in first_err.get("loc", []))
            msg = first_err.get("msg", str(exc))
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="SCHEMA_VALIDATION_ERROR",
                content=f"参数校验失败（字段 '{loc}'）：{msg}。请对照工具 Schema 修正参数后重试。",
            )

    def _ok(self, call: ToolCall, payload: object) -> ToolResult:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            content=json.dumps(payload, ensure_ascii=False),
        )

    def _err(self, call: ToolCall, code: str, message: str) -> ToolResult:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=False,
            error_code=code,
            content=message,
        )

    def _get_user(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = GetUserArgs.model_validate(call.arguments)
        if not args.user_id and not args.email:
            return self._err(call, "INVALID_ARGUMENT", "必须提供 user_id 或 email 至少一项。")
        if args.user_id:
            row = db.fetch_one("SELECT * FROM users WHERE user_id = ?", (args.user_id,))
        else:
            row = db.fetch_one("SELECT * FROM users WHERE email = ?", (args.email,))
        if row is None:
            return self._err(call, "NOT_FOUND", "未查询到对应用户，请核对 user_id 或 email。")
        return self._ok(call, row)

    def _list_user_orders(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = ListUserOrdersArgs.model_validate(call.arguments)
        user = db.fetch_one("SELECT user_id FROM users WHERE user_id = ?", (args.user_id,))
        if user is None:
            return self._err(call, "NOT_FOUND", f"用户 '{args.user_id}' 不存在。")
        if args.status:
            rows = db.fetch_all(
                "SELECT * FROM orders WHERE user_id = ? AND status = ? ORDER BY order_id",
                (args.user_id, args.status),
            )
        else:
            rows = db.fetch_all(
                "SELECT * FROM orders WHERE user_id = ? ORDER BY order_id",
                (args.user_id,),
            )
        return self._ok(call, {"user_id": args.user_id, "orders": rows})

    def _get_order_detail(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = OrderIdArgs.model_validate(call.arguments)
        row = db.fetch_one(
            """
            SELECT o.*, p.name AS product_name, p.stock AS current_stock, u.tier AS user_tier
            FROM orders o
            JOIN products p ON o.product_id = p.product_id
            JOIN users u ON o.user_id = u.user_id
            WHERE o.order_id = ?
            """,
            (args.order_id,),
        )
        if row is None:
            return self._err(call, "NOT_FOUND", f"订单 '{args.order_id}' 不存在。")
        return self._ok(call, row)

    def _check_inventory(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = ProductIdArgs.model_validate(call.arguments)
        row = db.fetch_one("SELECT * FROM products WHERE product_id = ?", (args.product_id,))
        if row is None:
            return self._err(call, "NOT_FOUND", f"商品 '{args.product_id}' 不存在。")
        return self._ok(call, row)

    def _update_order_address(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = UpdateOrderAddressArgs.model_validate(call.arguments)
        order = db.fetch_one("SELECT * FROM orders WHERE order_id = ?", (args.order_id,))
        if order is None:
            return self._err(call, "NOT_FOUND", f"订单 '{args.order_id}' 不存在。")
        if order["status"] not in ("pending", "paid"):
            return self._err(
                call,
                "BUSINESS_RULE_VIOLATION",
                (
                    f"订单 '{args.order_id}' 当前状态为 '{order['status']}'，不允许直接修改收货地址。"
                    "请改用 create_support_ticket(category='address_change') 提交人工拦截工单。"
                ),
            )
        db.conn.execute(
            "UPDATE orders SET shipping_address = ? WHERE order_id = ?",
            (args.new_address.strip(), args.order_id),
        )
        db.conn.commit()
        updated = db.fetch_one("SELECT * FROM orders WHERE order_id = ?", (args.order_id,))
        return self._ok(call, {"updated": True, "order": updated})

    def _cancel_order(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = CancelOrderArgs.model_validate(call.arguments)
        order = db.fetch_one("SELECT * FROM orders WHERE order_id = ?", (args.order_id,))
        if order is None:
            return self._err(call, "NOT_FOUND", f"订单 '{args.order_id}' 不存在。")
        if order["status"] not in ("pending", "paid"):
            return self._err(
                call,
                "BUSINESS_RULE_VIOLATION",
                f"订单 '{args.order_id}' 当前状态为 '{order['status']}'，无法直接取消。",
            )

        refund_amount = float(order["total_amount"]) if order["status"] == "paid" else 0.0
        with db.conn:
            db.conn.execute(
                "UPDATE orders SET status = 'cancelled' WHERE order_id = ?",
                (args.order_id,),
            )
            db.conn.execute(
                "UPDATE products SET stock = stock + ? WHERE product_id = ?",
                (int(order["quantity"]), order["product_id"]),
            )
            if refund_amount > 0:
                db.conn.execute(
                    "UPDATE users SET balance = balance + ? WHERE user_id = ?",
                    (refund_amount, order["user_id"]),
                )

        user_after = db.fetch_one("SELECT user_id, balance FROM users WHERE user_id = ?", (order["user_id"],))
        prod_after = db.fetch_one("SELECT product_id, stock FROM products WHERE product_id = ?", (order["product_id"],))
        return self._ok(
            call,
            {
                "cancelled": True,
                "order_id": args.order_id,
                "reason": args.reason,
                "refund_amount": refund_amount,
                "user_balance_after": user_after["balance"] if user_after else None,
                "product_stock_after": prod_after["stock"] if prod_after else None,
            },
        )

    def _issue_coupon(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = IssueCouponArgs.model_validate(call.arguments)
        user = db.fetch_one("SELECT * FROM users WHERE user_id = ?", (args.user_id,))
        if user is None:
            return self._err(call, "NOT_FOUND", f"用户 '{args.user_id}' 不存在。")

        limit = 100.0 if user["tier"] == "gold" else 50.0
        if args.amount > limit:
            return self._err(
                call,
                "POLICY_LIMIT_EXCEEDED",
                (
                    f"发放失败：用户 '{args.user_id}' 为 {user['tier']} 会员，"
                    f"单张优惠券上限为 {limit:.0f} 元（请求金额 {args.amount:.0f} 元超限）。"
                    f"建议先发放上限内金额（不超过 {limit:.0f} 元），差额通过 create_support_ticket(category='refund_escalation') 升级处理。"
                ),
            )

        coupon_id = db.next_id("coupons", "CPN")
        with db.conn:
            db.conn.execute(
                "INSERT INTO coupons (coupon_id, user_id, amount, reason, status) VALUES (?, ?, ?, ?, 'active')",
                (coupon_id, args.user_id, float(args.amount), args.reason.strip()),
            )
        return self._ok(
            call,
            {
                "issued": True,
                "coupon_id": coupon_id,
                "user_id": args.user_id,
                "amount": float(args.amount),
            },
        )

    def _create_support_ticket(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = CreateSupportTicketArgs.model_validate(call.arguments)
        user = db.fetch_one("SELECT user_id FROM users WHERE user_id = ?", (args.user_id,))
        if user is None:
            return self._err(call, "NOT_FOUND", f"用户 '{args.user_id}' 不存在。")
        if args.order_id is not None:
            order = db.fetch_one("SELECT order_id FROM orders WHERE order_id = ?", (args.order_id,))
            if order is None:
                return self._err(call, "NOT_FOUND", f"关联订单 '{args.order_id}' 不存在。")

        ticket_id = db.next_id("tickets", "TKT")
        with db.conn:
            db.conn.execute(
                """
                INSERT INTO tickets (ticket_id, user_id, order_id, category, summary, status)
                VALUES (?, ?, ?, ?, ?, 'open')
                """,
                (ticket_id, args.user_id, args.order_id, args.category, args.summary.strip()),
            )
        return self._ok(
            call,
            {
                "created": True,
                "ticket_id": ticket_id,
                "user_id": args.user_id,
                "order_id": args.order_id,
                "category": args.category,
            },
        )

    def _query_readonly_sql(self, db: SandboxDatabase, call: ToolCall) -> ToolResult:
        args = ReadonlySqlArgs.model_validate(call.arguments)
        sql = args.sql.strip().rstrip(";")
        if ";" in sql:
            return self._err(call, "SQL_POLICY_VIOLATION", "仅允许执行单条 SELECT 语句，禁止多语句分号。")
        if not sql.lower().startswith("select "):
            return self._err(call, "SQL_POLICY_VIOLATION", "只读 SQL 工具仅允许以 SELECT 开头的查询。")
        if _FORBIDDEN_SQL_RE.search(sql):
            return self._err(call, "SQL_POLICY_VIOLATION", "检测到禁止的写操作或系统关键字。")
        try:
            rows = db.fetch_all(sql)
        except Exception as exc:
            return self._err(call, "SQL_EXECUTION_ERROR", f"SQL 执行错误：{exc}")
        return self._ok(call, {"row_count": len(rows), "rows": rows[:50]})
