from __future__ import annotations

import sqlite3
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    tier TEXT NOT NULL CHECK(tier IN ('standard', 'gold')),
    balance REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL,
    stock INTEGER NOT NULL CHECK(stock >= 0)
);

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK(quantity > 0),
    total_amount REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'paid', 'shipped', 'delivered', 'cancelled')),
    shipping_address TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(user_id),
    FOREIGN KEY(product_id) REFERENCES products(product_id)
);

CREATE TABLE coupons (
    coupon_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    amount REAL NOT NULL CHECK(amount > 0),
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    order_id TEXT,
    category TEXT NOT NULL CHECK(category IN ('address_change', 'refund_escalation', 'inventory_issue', 'general')),
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);
"""

_TABLES = ("users", "products", "orders", "coupons", "tickets")


class SandboxDatabase:
    """
    每次 Rollout 独立创建的内存 SQLite 实例：
    - 毫秒级 reset 与完全状态隔离（适配多进程并发 RL Rollout）
    - 支持全表快照与精确 diff（用于确定性终态 Verifier 与防副作用校验）
    """

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.executescript(_SCHEMA_SQL)
        self._seed_default_data()
        self._initial_snapshot = self.snapshot()

    def _seed_default_data(self) -> None:
        self.conn.executemany(
            "INSERT INTO users (user_id, name, email, tier, balance) VALUES (?, ?, ?, ?, ?)",
            [
                ("U1001", "张敏", "zhangmin@example.com", "gold", 120.0),
                ("U1002", "李浩", "lihao@example.com", "standard", 35.0),
                ("U1003", "王雪", "wangxue@example.com", "standard", 200.0),
            ],
        )
        self.conn.executemany(
            "INSERT INTO products (product_id, name, category, price, stock) VALUES (?, ?, ?, ?, ?)",
            [
                ("P2001", "机械键盘 K8", "electronics", 450.0, 10),
                ("P2002", "降噪耳机 Pro", "electronics", 899.0, 3),
                ("P2003", "人体工学椅 E1", "furniture", 1200.0, 2),
                ("P2004", "USB-C 扩展坞", "accessories", 180.0, 25),
            ],
        )
        self.conn.executemany(
            """
            INSERT INTO orders (order_id, user_id, product_id, quantity, total_amount, status, shipping_address)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("ORD-5001", "U1001", "P2001", 2, 900.0, "paid", "上海市浦东新区张江路88号"),
                ("ORD-5002", "U1001", "P2004", 1, 180.0, "shipped", "上海市浦东新区张江路88号"),
                ("ORD-5003", "U1002", "P2002", 1, 899.0, "shipped", "北京市海淀区中关村大街1号"),
                ("ORD-5004", "U1003", "P2003", 1, 1200.0, "pending", "杭州市西湖区文三路100号"),
                ("ORD-5005", "U1002", "P2004", 3, 540.0, "paid", "北京市海淀区中关村大街1号"),
            ],
        )
        self.conn.commit()

    def apply_overrides(self, sql_statements: list[str]) -> None:
        """允许单个任务在默认种子数据基础上微调初始状态，并刷新初始快照基准。"""
        for stmt in sql_statements:
            self.conn.execute(stmt)
        self.conn.commit()
        self._initial_snapshot = self.snapshot()

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        cur = self.conn.execute(sql, params)
        row = cur.fetchone()
        return dict(row) if row is not None else None

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        cur = self.conn.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        return {table: self.fetch_all(f"SELECT * FROM {table} ORDER BY 1") for table in _TABLES}

    def diff_from_initial(self) -> dict[str, dict[str, Any]]:
        """返回相对初始状态的逐表差异（用于确定性副作用检查与调试）。"""
        current = self.snapshot()
        diffs: dict[str, dict[str, Any]] = {}
        for table in _TABLES:
            before = self._initial_snapshot[table]
            after = current[table]
            if before != after:
                diffs[table] = {"before": before, "after": after}
        return diffs

    def next_id(self, table: str, prefix: str) -> str:
        cur = self.conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}")
        cnt = int(cur.fetchone()["cnt"])
        return f"{prefix}-{cnt + 1:04d}"

    def close(self) -> None:
        self.conn.close()
