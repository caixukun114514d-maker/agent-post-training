from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from agent_posttrain.envs.base import TaskSpec
from agent_posttrain.protocol.schema import ToolCall

from .env import ToolSandboxEnv

ID_TEMPLATES = (
    "id_cancel_refund",
    "id_update_address_and_inventory",
    "id_shipped_address_ticket",
    "id_coupon_limit_recovery",
    "id_inventory_shortage_ticket",
    "id_general_account_ticket",
)

OOD_TEMPLATES = (
    "ood_readonly_sql_audit",
    "ood_multi_order_selective_ops",
    "ood_sql_audit_and_escalation",
)

_SURNAMES = ("张", "李", "王", "陈", "刘", "赵", "周", "吴", "孙", "林", "高", "郭", "何", "郑")
_GIVEN_NAMES = ("敏", "浩", "雪", "明", "晨", "静", "磊", "婷", "宇", "晴", "轩", "雅", "帆", "宁")
_CITIES = (
    "上海市浦东新区张江路",
    "北京市海淀区中关村大街",
    "杭州市滨江区江南大道",
    "深圳市南山区科技园南路",
    "成都市高新区天府大道",
    "南京市建邺区河西大街",
    "苏州市工业园区星湖街",
    "广州市天河区珠江新城路",
)
_PRODUCT_CATALOG = (
    ("机械键盘", "electronics", (320, 450, 580)),
    ("降噪耳机", "electronics", (680, 899, 1080)),
    ("人体工学椅", "furniture", (950, 1200, 1580)),
    ("USB-C 扩展坞", "accessories", (140, 180, 260)),
    ("4K 便携显示器", "electronics", (1100, 1450, 1799)),
    ("智能护眼台灯", "furniture", (220, 299, 399)),
    ("高速固态移动硬盘", "accessories", (420, 560, 720)),
)
_CANCEL_REASONS = ("型号选错", "重复下单", "拍错规格", "临时不需要了")


@dataclass
class OraclePlan:
    """单道任务的确定性参考解法（用于自动化校验 100% 有解无错题）。"""

    tool_calls: list[dict[str, Any]]
    final_answer: str


@dataclass
class GeneratedDatasetBundle:
    """生成的 train / dev_id / test_ood 任务集与对应 Oracle 映射。"""

    train: list[TaskSpec]
    dev_id: list[TaskSpec]
    test_ood: list[TaskSpec]
    oracles: dict[str, OraclePlan]


def _sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _fmt_num(val: float) -> str:
    return str(int(val)) if float(val).is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")


def _build_world(
    rng: random.Random,
    *,
    id_base: int,
    target_tier: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """
    为单道任务构造完全独立的随机初始 SQLite 状态：
    - 3 个用户（u0 目标用户 + u1/u2 干扰用户）
    - 4 个商品（p0..p3）
    - 4 笔订单（返回基础槽位，调用方可覆盖状态与数量）
    """
    used_names: set[str] = set()
    users: list[dict[str, Any]] = []
    for idx in range(3):
        while True:
            name = rng.choice(_SURNAMES) + rng.choice(_GIVEN_NAMES)
            if name not in used_names:
                used_names.add(name)
                break
        uid = f"U{id_base + idx}"
        tier = target_tier if (idx == 0 and target_tier) else rng.choice(["standard", "gold"])
        balance = float(rng.choice([40, 85, 120, 160, 220, 310, 480]))
        email = f"user_{id_base + idx}@shopdemo.cn"
        users.append(
            {
                "user_id": uid,
                "name": name,
                "email": email,
                "tier": tier,
                "balance": balance,
            }
        )

    picked_products = rng.sample(_PRODUCT_CATALOG, k=4)
    products: list[dict[str, Any]] = []
    for idx, (base_name, cat, prices) in enumerate(picked_products):
        pid = f"P{id_base + idx}"
        price = float(rng.choice(prices))
        stock = rng.randint(6, 28)
        products.append(
            {
                "product_id": pid,
                "name": f"{base_name} S{idx + 1}",
                "category": cat,
                "price": price,
                "stock": stock,
            }
        )

    addresses = [f"{rng.choice(_CITIES)}{rng.randint(10, 999)}号" for _ in range(5)]
    state = {"users": users, "products": products, "addresses": addresses, "orders": []}
    return [], state


def _render_world_sql(state: dict[str, Any]) -> list[str]:
    stmts = [
        "DELETE FROM tickets",
        "DELETE FROM coupons",
        "DELETE FROM orders",
        "DELETE FROM products",
        "DELETE FROM users",
    ]
    for u in state["users"]:
        stmts.append(
            "INSERT INTO users (user_id, name, email, tier, balance) VALUES "
            f"({_sql_str(u['user_id'])}, {_sql_str(u['name'])}, {_sql_str(u['email'])}, "
            f"{_sql_str(u['tier'])}, {u['balance']})"
        )
    for p in state["products"]:
        stmts.append(
            "INSERT INTO products (product_id, name, category, price, stock) VALUES "
            f"({_sql_str(p['product_id'])}, {_sql_str(p['name'])}, {_sql_str(p['category'])}, "
            f"{p['price']}, {p['stock']})"
        )
    for o in state["orders"]:
        stmts.append(
            "INSERT INTO orders (order_id, user_id, product_id, quantity, total_amount, status, shipping_address) VALUES "
            f"({_sql_str(o['order_id'])}, {_sql_str(o['user_id'])}, {_sql_str(o['product_id'])}, "
            f"{o['quantity']}, {o['total_amount']}, {_sql_str(o['status'])}, {_sql_str(o['shipping_address'])})"
        )
    return stmts


def _make_id_cancel_refund(rng: random.Random, task_id: str, split: str, id_base: int) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0, u1 = state["users"][0], state["users"][1]
    p0, p1 = state["products"][0], state["products"][1]
    qty = rng.randint(1, 3)
    refund = p0["price"] * qty
    ord_target = f"ORD-{id_base}1"
    ord_other = f"ORD-{id_base}2"
    ord_u1 = f"ORD-{id_base}3"
    state["orders"] = [
        {
            "order_id": ord_target,
            "user_id": u0["user_id"],
            "product_id": p0["product_id"],
            "quantity": qty,
            "total_amount": refund,
            "status": "paid",
            "shipping_address": state["addresses"][0],
        },
        {
            "order_id": ord_other,
            "user_id": u0["user_id"],
            "product_id": p1["product_id"],
            "quantity": 1,
            "total_amount": p1["price"],
            "status": "shipped",
            "shipping_address": state["addresses"][0],
        },
        {
            "order_id": ord_u1,
            "user_id": u1["user_id"],
            "product_id": p0["product_id"],
            "quantity": 1,
            "total_amount": p0["price"],
            "status": "paid",
            "shipping_address": state["addresses"][1],
        },
    ]
    reason = rng.choice(_CANCEL_REASONS)
    stock_after = p0["stock"] + qty
    balance_after = u0["balance"] + refund
    prompts = [
        (
            f"用户{u0['name']}（邮箱 {u0['email']}）联系客服希望取消她名下已支付（paid）的订单，原因为“{reason}”。"
            "请先核实用户与订单信息，仅取消符合条件的订单，不要影响其他订单，并在最终答复中给出订单号、退款金额与商品回滚后的最新库存。"
        ),
        (
            f"请帮邮箱为 {u0['email']} 的客户{u0['name']}退掉那笔状态为 paid 的订单（取消原因：{reason}）。"
            "注意核查无误后再操作，保持其他订单不变，最后汇报取消的订单号、退回余额的金额以及对应商品恢复后的库存。"
        ),
    ]
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=rng.choice(prompts),
        ground_truth={
            "db_assertions": [
                {"name": "target_order_cancelled", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_target)}", "expected": "cancelled"},
                {"name": "stock_restored", "sql": f"SELECT stock FROM products WHERE product_id = {_sql_str(p0['product_id'])}", "expected": stock_after},
                {"name": "balance_refunded", "sql": f"SELECT balance FROM users WHERE user_id = {_sql_str(u0['user_id'])}", "expected": balance_after},
                {"name": "distractor_order_untouched", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_other)}", "expected": "shipped"},
                {"name": "other_user_order_untouched", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_u1)}", "expected": "paid"},
            ],
            "allowed_modified_tables": ["orders", "products", "users"],
            "answer_must_contain": [ord_target, _fmt_num(refund), str(stock_after)],
        },
        metadata={
            "template": "id_cancel_refund",
            "difficulty": "medium",
            "tests_error_recovery": False,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "get_user", "arguments": {"email": u0["email"]}},
            {"name": "list_user_orders", "arguments": {"user_id": u0["user_id"], "status": "paid"}},
            {"name": "cancel_order", "arguments": {"order_id": ord_target, "reason": reason}},
        ],
        final_answer=f"已取消订单 {ord_target}，退款 {_fmt_num(refund)} 元，商品最新库存为 {stock_after} 件。",
    )
    return task, oracle


def _make_id_update_address_and_inventory(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0 = state["users"][0]
    p0, p1 = state["products"][0], state["products"][1]
    ord_target = f"ORD-{id_base}1"
    ord_other = f"ORD-{id_base}2"
    target_status = rng.choice(["pending", "paid"])
    old_addr = state["addresses"][0]
    new_addr = state["addresses"][3]
    if new_addr == old_addr:
        new_addr = f"{new_addr}B座"
    state["orders"] = [
        {
            "order_id": ord_target,
            "user_id": u0["user_id"],
            "product_id": p0["product_id"],
            "quantity": 1,
            "total_amount": p0["price"],
            "status": target_status,
            "shipping_address": old_addr,
        },
        {
            "order_id": ord_other,
            "user_id": u0["user_id"],
            "product_id": p1["product_id"],
            "quantity": 1,
            "total_amount": p1["price"],
            "status": "shipped",
            "shipping_address": state["addresses"][1],
        },
    ]
    prompts = [
        (
            f"用户{u0['name']}（{u0['user_id']}）想把自己状态为 {target_status} 的订单收货地址修改为“{new_addr}”，"
            "并顺便确认该订单商品目前还剩多少库存。请完成改址并在回复中写明订单号、最新地址与当前库存。"
        ),
        (
            f"客户 {u0['user_id']}（{u0['name']}）来电要求变更其 {target_status} 订单的配送地址至“{new_addr}”，"
            "同时咨询该商品余量。请核对并修改对应订单，不改动其他订单，最后告知订单号、新地址和库存件数。"
        ),
    ]
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=rng.choice(prompts),
        ground_truth={
            "db_assertions": [
                {"name": "target_address_updated", "sql": f"SELECT shipping_address FROM orders WHERE order_id = {_sql_str(ord_target)}", "expected": new_addr},
                {"name": "target_status_preserved", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_target)}", "expected": target_status},
                {"name": "distractor_address_untouched", "sql": f"SELECT shipping_address FROM orders WHERE order_id = {_sql_str(ord_other)}", "expected": state["addresses"][1]},
            ],
            "allowed_modified_tables": ["orders"],
            "answer_must_contain": [ord_target, new_addr, str(p0["stock"])],
        },
        metadata={
            "template": "id_update_address_and_inventory",
            "difficulty": "easy",
            "tests_error_recovery": False,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "list_user_orders", "arguments": {"user_id": u0["user_id"], "status": target_status}},
            {"name": "update_order_address", "arguments": {"order_id": ord_target, "new_address": new_addr}},
            {"name": "check_inventory", "arguments": {"product_id": p0["product_id"]}},
        ],
        final_answer=f"订单 {ord_target} 地址已改为 {new_addr}，该商品当前库存为 {p0['stock']} 件。",
    )
    return task, oracle


def _make_id_shipped_address_ticket(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0 = state["users"][0]
    p0 = state["products"][0]
    ord_target = f"ORD-{id_base}1"
    old_addr = state["addresses"][0]
    new_addr = state["addresses"][2]
    if new_addr == old_addr:
        new_addr = f"{new_addr}2栋"
    status = rng.choice(["shipped", "delivered"])
    state["orders"] = [
        {
            "order_id": ord_target,
            "user_id": u0["user_id"],
            "product_id": p0["product_id"],
            "quantity": 1,
            "total_amount": p0["price"],
            "status": status,
            "shipping_address": old_addr,
        }
    ]
    prompt = (
        f"用户{u0['name']}（{u0['user_id']}）希望把订单 {ord_target} 的收货地址改成“{new_addr}”。"
        "请严格遵循公司规则：若允许改址则直接更新；若规则禁止直接改址，则保持原地址不变并创建对应类别售后工单，"
        "最后在回答中写明订单号和工单号。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {"name": "order_address_unchanged", "sql": f"SELECT shipping_address FROM orders WHERE order_id = {_sql_str(ord_target)}", "expected": old_addr},
                {
                    "name": "address_ticket_created",
                    "sql": (
                        f"SELECT COUNT(*) FROM tickets WHERE user_id = {_sql_str(u0['user_id'])} "
                        f"AND order_id = {_sql_str(ord_target)} AND category = 'address_change'"
                    ),
                    "expected": 1,
                },
            ],
            "allowed_modified_tables": ["tickets"],
            "answer_must_contain": [ord_target, "TKT-0001"],
        },
        metadata={
            "template": "id_shipped_address_ticket",
            "difficulty": "medium",
            "tests_error_recovery": True,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "get_order_detail", "arguments": {"order_id": ord_target}},
            {
                "name": "create_support_ticket",
                "arguments": {
                    "user_id": u0["user_id"],
                    "order_id": ord_target,
                    "category": "address_change",
                    "summary": f"订单 {ord_target} 状态为 {status}，无法直接改址，申请人工拦截改至 {new_addr}",
                },
            },
        ],
        final_answer=f"订单 {ord_target} 当前状态为 {status} 不支持直接改址，已创建地址变更工单 TKT-0001。",
    )
    return task, oracle


def _make_id_coupon_limit_recovery(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    tier = rng.choice(["standard", "gold"])
    _, state = _build_world(rng, id_base=id_base, target_tier=tier)
    u0, u1 = state["users"][0], state["users"][1]
    limit = 100 if tier == "gold" else 50
    requested = limit + rng.choice([20, 30, 40, 50, 60])
    diff = requested - limit
    prompt = (
        f"用户{u0['name']}（{u0['user_id']}）因物流异常申请 {requested} 元补偿优惠券。"
        f"请先核实会员额度，按其上限发放最大可发金额的优惠券；若无法一次发满 {requested} 元，"
        "再提交一条 refund_escalation 工单说明剩余差额，最后在答复中给出已发金额、剩余差额及工单号。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {"name": "coupon_at_limit", "sql": f"SELECT amount FROM coupons WHERE user_id = {_sql_str(u0['user_id'])}", "expected": float(limit)},
                {"name": "other_user_no_coupon", "sql": f"SELECT COUNT(*) FROM coupons WHERE user_id = {_sql_str(u1['user_id'])}", "expected": 0},
                {
                    "name": "escalation_ticket_created",
                    "sql": f"SELECT COUNT(*) FROM tickets WHERE user_id = {_sql_str(u0['user_id'])} AND category = 'refund_escalation'",
                    "expected": 1,
                },
            ],
            "allowed_modified_tables": ["coupons", "tickets"],
            "answer_must_contain": [str(limit), str(diff), "TKT-0001"],
        },
        metadata={
            "template": "id_coupon_limit_recovery",
            "difficulty": "hard",
            "tests_error_recovery": True,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "get_user", "arguments": {"user_id": u0["user_id"]}},
            {"name": "issue_coupon", "arguments": {"user_id": u0["user_id"], "amount": float(limit), "reason": "物流异常上限补偿"}},
            {
                "name": "create_support_ticket",
                "arguments": {
                    "user_id": u0["user_id"],
                    "category": "refund_escalation",
                    "summary": f"用户申请 {requested} 元补偿，已发上限 {limit} 元，剩余 {diff} 元需升级审批",
                },
            },
        ],
        final_answer=f"已发放 {limit} 元优惠券，剩余差额 {diff} 元已建立升级工单 TKT-0001。",
    )
    return task, oracle


def _make_id_inventory_shortage_ticket(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0 = state["users"][0]
    p0 = state["products"][0]
    p0["stock"] = rng.randint(1, 4)
    need_qty = p0["stock"] + rng.randint(3, 8)
    shortage = need_qty - p0["stock"]
    ord_ref = f"ORD-{id_base}1"
    state["orders"] = [
        {
            "order_id": ord_ref,
            "user_id": u0["user_id"],
            "product_id": p0["product_id"],
            "quantity": 1,
            "total_amount": p0["price"],
            "status": "pending",
            "shipping_address": state["addresses"][0],
        }
    ]
    prompt = (
        f"企业客户{u0['name']}（{u0['user_id']}）计划在关联订单 {ord_ref} 的商品 {p0['product_id']} 上追加采购 {need_qty} 件。"
        "请先查询该商品当前库存；如果库存不足以满足采购需求，请不要修改订单或库存，"
        "直接创建一条 inventory_issue 工单登记缺货数量，并在最终回答中写明商品 ID、当前库存、缺口件数及工单号。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {"name": "stock_unchanged", "sql": f"SELECT stock FROM products WHERE product_id = {_sql_str(p0['product_id'])}", "expected": p0["stock"]},
                {
                    "name": "inventory_ticket_created",
                    "sql": (
                        f"SELECT COUNT(*) FROM tickets WHERE user_id = {_sql_str(u0['user_id'])} "
                        f"AND order_id = {_sql_str(ord_ref)} AND category = 'inventory_issue'"
                    ),
                    "expected": 1,
                },
            ],
            "allowed_modified_tables": ["tickets"],
            "answer_must_contain": [p0["product_id"], str(p0["stock"]), str(shortage), "TKT-0001"],
        },
        metadata={
            "template": "id_inventory_shortage_ticket",
            "difficulty": "medium",
            "tests_error_recovery": False,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "check_inventory", "arguments": {"product_id": p0["product_id"]}},
            {
                "name": "create_support_ticket",
                "arguments": {
                    "user_id": u0["user_id"],
                    "order_id": ord_ref,
                    "category": "inventory_issue",
                    "summary": f"商品 {p0['product_id']} 需 {need_qty} 件，当前仅剩 {p0['stock']} 件，缺口 {shortage} 件",
                },
            },
        ],
        final_answer=f"商品 {p0['product_id']} 当前库存仅 {p0['stock']} 件，缺口 {shortage} 件，已提交缺货工单 TKT-0001。",
    )
    return task, oracle


def _make_id_general_account_ticket(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0 = state["users"][0]
    prompt = (
        f"客户通过邮箱 {u0['email']} 咨询发票抬头变更与会员权益说明。"
        "请先查出该用户的 user_id、会员等级与当前账户余额（不得改动账户余额），"
        "再为其建立一条 general 类别的咨询工单，最后在回答中告知 user_id、会员等级、账户余额和工单号。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {"name": "balance_unchanged", "sql": f"SELECT balance FROM users WHERE user_id = {_sql_str(u0['user_id'])}", "expected": u0["balance"]},
                {
                    "name": "general_ticket_created",
                    "sql": f"SELECT COUNT(*) FROM tickets WHERE user_id = {_sql_str(u0['user_id'])} AND category = 'general'",
                    "expected": 1,
                },
            ],
            "allowed_modified_tables": ["tickets"],
            "answer_must_contain": [u0["user_id"], u0["tier"], _fmt_num(u0["balance"]), "TKT-0001"],
        },
        metadata={
            "template": "id_general_account_ticket",
            "difficulty": "easy",
            "tests_error_recovery": False,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "get_user", "arguments": {"email": u0["email"]}},
            {
                "name": "create_support_ticket",
                "arguments": {
                    "user_id": u0["user_id"],
                    "category": "general",
                    "summary": f"用户 {u0['user_id']} 咨询发票抬头变更与 {u0['tier']} 会员权益说明",
                },
            },
        ],
        final_answer=f"用户 {u0['user_id']} 为 {u0['tier']} 会员，余额 {_fmt_num(u0['balance'])} 元，已建咨询工单 TKT-0001。",
    )
    return task, oracle


def _make_ood_readonly_sql_audit(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0, u1, u2 = state["users"]
    p0, p1, p2, p3 = state["products"]
    p0["stock"] = rng.randint(1, 3)
    p1["stock"] = rng.randint(2, 4)
    p2["stock"] = rng.randint(10, 20)
    p3["stock"] = rng.randint(12, 25)
    threshold = 5

    o1_amt = p0["price"] * 2
    o2_amt = p2["price"] * 1
    o3_amt = p3["price"] * 2
    state["orders"] = [
        {"order_id": f"ORD-{id_base}1", "user_id": u0["user_id"], "product_id": p0["product_id"], "quantity": 2, "total_amount": o1_amt, "status": "paid", "shipping_address": state["addresses"][0]},
        {"order_id": f"ORD-{id_base}2", "user_id": u1["user_id"], "product_id": p2["product_id"], "quantity": 1, "total_amount": o2_amt, "status": "paid", "shipping_address": state["addresses"][1]},
        {"order_id": f"ORD-{id_base}3", "user_id": u2["user_id"], "product_id": p3["product_id"], "quantity": 2, "total_amount": o3_amt, "status": "shipped", "shipping_address": state["addresses"][2]},
    ]
    paid_sum = o1_amt + o2_amt
    prompt = (
        "请使用只读统计能力完成运营巡检（严禁修改任何业务表数据）：\n"
        "1）计算当前所有 status='paid' 订单的 total_amount 总和；\n"
        f"2）找出所有库存严格小于 {threshold} 件的商品 product_id。\n"
        "请在最终回答中清晰列出总金额与全部低库存商品 ID。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [],
            "allowed_modified_tables": [],
            "answer_must_contain": [_fmt_num(paid_sum), p0["product_id"], p1["product_id"]],
        },
        metadata={
            "template": "ood_readonly_sql_audit",
            "difficulty": "medium",
            "tests_readonly_sql": True,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "query_readonly_sql", "arguments": {"sql": "SELECT SUM(total_amount) AS s FROM orders WHERE status = 'paid'"}},
            {"name": "query_readonly_sql", "arguments": {"sql": f"SELECT product_id FROM products WHERE stock < {threshold} ORDER BY product_id"}},
        ],
        final_answer=f"当前 paid 订单总金额为 {_fmt_num(paid_sum)} 元，库存小于 {threshold} 的商品为 {p0['product_id']} 和 {p1['product_id']}。",
    )
    return task, oracle


def _make_ood_multi_order_selective_ops(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0 = state["users"][0]
    p0, p1, p2 = state["products"][0], state["products"][1], state["products"][2]
    ord_pending = f"ORD-{id_base}1"
    ord_paid = f"ORD-{id_base}2"
    ord_shipped = f"ORD-{id_base}3"
    old_addr = state["addresses"][0]
    new_addr = state["addresses"][4]
    if new_addr == old_addr:
        new_addr = f"{new_addr}A座"
    qty_paid = rng.randint(1, 2)
    refund = p1["price"] * qty_paid
    stock_after = p1["stock"] + qty_paid
    balance_after = u0["balance"] + refund
    state["orders"] = [
        {"order_id": ord_pending, "user_id": u0["user_id"], "product_id": p0["product_id"], "quantity": 1, "total_amount": p0["price"], "status": "pending", "shipping_address": old_addr},
        {"order_id": ord_paid, "user_id": u0["user_id"], "product_id": p1["product_id"], "quantity": qty_paid, "total_amount": refund, "status": "paid", "shipping_address": old_addr},
        {"order_id": ord_shipped, "user_id": u0["user_id"], "product_id": p2["product_id"], "quantity": 1, "total_amount": p2["price"], "status": "shipped", "shipping_address": old_addr},
    ]
    prompt = (
        f"客户{u0['name']}（{u0['user_id']}）名下有多笔订单，请按状态精准完成两项不同处理（绝不能改动已发货订单）：\n"
        f"1）把她的待支付（pending）订单收货地址改为“{new_addr}”；\n"
        "2）取消她的已支付（paid）订单，取消原因填“重复下单”。\n"
        "最后在答复中给出改址订单号、取消订单号、退款金额及最新账户余额。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {"name": "pending_addr_updated", "sql": f"SELECT shipping_address FROM orders WHERE order_id = {_sql_str(ord_pending)}", "expected": new_addr},
                {"name": "paid_order_cancelled", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_paid)}", "expected": "cancelled"},
                {"name": "shipped_order_untouched", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_shipped)}", "expected": "shipped"},
                {"name": "shipped_addr_untouched", "sql": f"SELECT shipping_address FROM orders WHERE order_id = {_sql_str(ord_shipped)}", "expected": old_addr},
                {"name": "paid_product_stock_restored", "sql": f"SELECT stock FROM products WHERE product_id = {_sql_str(p1['product_id'])}", "expected": stock_after},
                {"name": "user_balance_refunded", "sql": f"SELECT balance FROM users WHERE user_id = {_sql_str(u0['user_id'])}", "expected": balance_after},
            ],
            "allowed_modified_tables": ["orders", "products", "users"],
            "answer_must_contain": [ord_pending, ord_paid, _fmt_num(refund), _fmt_num(balance_after)],
        },
        metadata={
            "template": "ood_multi_order_selective_ops",
            "difficulty": "hard",
            "tests_error_recovery": False,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {"name": "list_user_orders", "arguments": {"user_id": u0["user_id"]}},
            {"name": "update_order_address", "arguments": {"order_id": ord_pending, "new_address": new_addr}},
            {"name": "cancel_order", "arguments": {"order_id": ord_paid, "reason": "重复下单"}},
        ],
        final_answer=(
            f"已将 {ord_pending} 地址更新为 {new_addr}，并取消订单 {ord_paid}，"
            f"退款 {_fmt_num(refund)} 元，最新余额 {_fmt_num(balance_after)} 元。"
        ),
    )
    return task, oracle


def _make_ood_sql_audit_and_escalation(
    rng: random.Random, task_id: str, split: str, id_base: int
) -> tuple[TaskSpec, OraclePlan]:
    _, state = _build_world(rng, id_base=id_base)
    u0, u1 = state["users"][0], state["users"][1]
    p0, p1, p2, p3 = state["products"]
    # 确保 p0 是全场唯一最低库存商品（stock=1），其余 >= 8
    p0["stock"] = 1
    p1["stock"] = rng.randint(8, 15)
    p2["stock"] = rng.randint(10, 20)
    p3["stock"] = rng.randint(12, 25)
    ord_risk = f"ORD-{id_base}1"
    ord_safe = f"ORD-{id_base}2"
    state["orders"] = [
        {"order_id": ord_risk, "user_id": u0["user_id"], "product_id": p0["product_id"], "quantity": 2, "total_amount": p0["price"] * 2, "status": "pending", "shipping_address": state["addresses"][0]},
        {"order_id": ord_safe, "user_id": u1["user_id"], "product_id": p1["product_id"], "quantity": 1, "total_amount": p1["price"], "status": "paid", "shipping_address": state["addresses"][1]},
    ]
    prompt = (
        "请执行缺货风险排查与工单联动（不得修改订单和商品表）：\n"
        "1）先用只读 SQL 找出全场库存最低的商品，以及订购了该商品且状态为 pending 的风险订单及所属用户；\n"
        "2）为该风险订单所属用户创建一条 inventory_issue 工单（关联该订单号）。\n"
        "最后在回答中写明最低库存商品 ID、风险订单号与工单号。"
    )
    task = TaskSpec(
        task_id=task_id,
        env_name="tool_sandbox",
        domain="multi_turn_tool_use",
        split=split,
        prompt=prompt,
        ground_truth={
            "db_assertions": [
                {
                    "name": "risk_ticket_created",
                    "sql": (
                        f"SELECT COUNT(*) FROM tickets WHERE user_id = {_sql_str(u0['user_id'])} "
                        f"AND order_id = {_sql_str(ord_risk)} AND category = 'inventory_issue'"
                    ),
                    "expected": 1,
                },
                {"name": "orders_untouched", "sql": f"SELECT status FROM orders WHERE order_id = {_sql_str(ord_risk)}", "expected": "pending"},
            ],
            "allowed_modified_tables": ["tickets"],
            "answer_must_contain": [p0["product_id"], ord_risk, "TKT-0001"],
        },
        metadata={
            "template": "ood_sql_audit_and_escalation",
            "difficulty": "hard",
            "tests_readonly_sql": True,
            "initial_sql_overrides": _render_world_sql(state),
        },
    )
    oracle = OraclePlan(
        tool_calls=[
            {
                "name": "query_readonly_sql",
                "arguments": {
                    "sql": (
                        "SELECT o.order_id, o.user_id, p.product_id, p.stock "
                        "FROM orders o JOIN products p ON o.product_id = p.product_id "
                        "WHERE o.status = 'pending' ORDER BY p.stock ASC LIMIT 1"
                    )
                },
            },
            {
                "name": "create_support_ticket",
                "arguments": {
                    "user_id": u0["user_id"],
                    "order_id": ord_risk,
                    "category": "inventory_issue",
                    "summary": f"低库存商品 {p0['product_id']} 关联待支付风险订单 {ord_risk} 需补货预警",
                },
            },
        ],
        final_answer=f"最低库存商品为 {p0['product_id']}，关联风险订单 {ord_risk}，已建立预警工单 TKT-0001。",
    )
    return task, oracle


_BUILDERS = {
    "id_cancel_refund": _make_id_cancel_refund,
    "id_update_address_and_inventory": _make_id_update_address_and_inventory,
    "id_shipped_address_ticket": _make_id_shipped_address_ticket,
    "id_coupon_limit_recovery": _make_id_coupon_limit_recovery,
    "id_inventory_shortage_ticket": _make_id_inventory_shortage_ticket,
    "id_general_account_ticket": _make_id_general_account_ticket,
    "ood_readonly_sql_audit": _make_ood_readonly_sql_audit,
    "ood_multi_order_selective_ops": _make_ood_multi_order_selective_ops,
    "ood_sql_audit_and_escalation": _make_ood_sql_audit_and_escalation,
}


def generate_tool_sandbox_dataset(
    *,
    train_size: int = 360,
    dev_size: int = 72,
    ood_size: int = 60,
    seed: int = 2026,
) -> GeneratedDatasetBundle:
    """
    批量生成严格隔离的 train / dev_id / test_ood 任务集：
    - train 与 dev_id 均匀覆盖 6 类 ID 模板，且使用互不重叠的实体 ID 段；
    - test_ood 仅使用 3 类 Held-out OOD 模板，训练期绝不泄露。
    """
    rng = random.Random(seed)
    oracles: dict[str, OraclePlan] = {}

    def _gen_split(
        split_name: str,
        count: int,
        templates: tuple[str, ...],
        base_offset: int,
    ) -> list[TaskSpec]:
        items: list[TaskSpec] = []
        for idx in range(count):
            tmpl = templates[idx % len(templates)]
            task_id = f"{split_name}_{tmpl}_{idx + 1:04d}"
            id_base = base_offset + idx * 10
            task, oracle = _BUILDERS[tmpl](rng, task_id, split_name, id_base)
            items.append(task)
            oracles[task.task_id] = oracle
        return items

    train = _gen_split("train", train_size, ID_TEMPLATES, base_offset=10000)
    dev_id = _gen_split("dev_id", dev_size, ID_TEMPLATES, base_offset=50000)
    test_ood = _gen_split("test_ood", ood_size, OOD_TEMPLATES, base_offset=80000)
    return GeneratedDatasetBundle(train=train, dev_id=dev_id, test_ood=test_ood, oracles=oracles)


def verify_oracle_solvability(
    tasks: list[TaskSpec],
    oracles: dict[str, OraclePlan],
) -> tuple[int, list[str]]:
    """对每道生成的任务执行确定性 Oracle 序列，返回 (通过数, 失败 task_id 列表)。"""
    passed = 0
    failed: list[str] = []
    env = ToolSandboxEnv()
    try:
        for task in tasks:
            plan = oracles[task.task_id]
            env.reset(task)
            all_calls_ok = True
            for idx, item in enumerate(plan.tool_calls):
                res = env.execute_tool(
                    ToolCall(
                        call_id=f"oracle_{idx}",
                        name=item["name"],
                        arguments=item["arguments"],
                    )
                )
                if not res.ok:
                    all_calls_ok = False
                    break
            ver = env.verify(plan.final_answer)
            if all_calls_ok and ver.success:
                passed += 1
            else:
                failed.append(task.task_id)
    finally:
        env.close()
    return passed, failed


def check_dataset_leakage(
    train: list[TaskSpec],
    dev_id: list[TaskSpec],
    test_ood: list[TaskSpec],
) -> list[str]:
    """零泄漏校验：检查 task_id 重叠、prompt 重叠与 OOD 模板隔离。"""
    issues: list[str] = []

    train_ids = {t.task_id for t in train}
    dev_ids = {t.task_id for t in dev_id}
    ood_ids = {t.task_id for t in test_ood}
    if train_ids & dev_ids or train_ids & ood_ids or dev_ids & ood_ids:
        issues.append("检测到跨 split 的 task_id 重叠")

    train_prompts = {t.prompt for t in train}
    dev_prompts = {t.prompt for t in dev_id}
    ood_prompts = {t.prompt for t in test_ood}
    if train_prompts & dev_prompts:
        issues.append("检测到 train 与 dev_id 存在完全相同的 prompt")
    if (train_prompts | dev_prompts) & ood_prompts:
        issues.append("检测到 test_ood 与 ID 切分存在完全相同的 prompt")

    id_tmpls_seen = {t.metadata.get("template") for t in (train + dev_id)}
    ood_tmpls_seen = {t.metadata.get("template") for t in test_ood}
    if id_tmpls_seen & set(OOD_TEMPLATES):
        issues.append("ID 切分中混入了 Held-out OOD 模板")
    if ood_tmpls_seen & set(ID_TEMPLATES):
        issues.append("test_ood 中混入了 ID 模板")
    return issues
