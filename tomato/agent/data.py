"""The refund agent's mock orders database (schema refund_agent): seed data and queries.

All names, phone numbers and emails are fictional. Timestamps are relative to "now" at
seeding time, so each scenario stays valid whenever the demo is reset:

  TMT-4521  Priya    45 min late                      -> approve full ₹420
  TMT-5108  Rahul    gulab jamun (₹120) missing        -> approve ₹120
  TMT-6230  Ananya   10 min late, food fine            -> deny
  TMT-6231  Ananya   changed her mind                  -> deny
  TMT-7001  Irfan    still on the way                  -> deny (not delivered yet)
  TMT-7002  Irfan    cancelled                          -> deny (already auto-refunded)
  TMT-8100  Arjun    cold pizza, 3 refunds this month   -> escalate
  TMT-8200  Kavya    wrong item (Hindi speaker)         -> approve full ₹480
  TMT-3001  Priya    3 days old                         -> deny (outside 48 h window)
"""

import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from tomato.resources import pg_pool

S = "refund_agent"

CUSTOMERS = [
    ("C1", "Priya Sharma", "9876543210", "priya.sharma@example.com"),
    ("C2", "Rahul Verma", "9812345678", "rahul.verma@example.com"),
    ("C3", "Ananya Iyer", "9900112233", "ananya.iyer@example.com"),
    ("C4", "Mohammed Irfan", "9845012345", "irfan.m@example.com"),
    ("C5", "Arjun Mehta", "9765432109", "arjun.mehta@example.com"),
    ("C6", "Kavya Reddy", "9123456780", "kavya.reddy@example.com"),
]


def _orders(now: datetime) -> list[dict[str, Any]]:
    h = timedelta(hours=1)
    m = timedelta(minutes=1)

    def order(oid, cid, restaurant, status, items, placed, promise_min=35, late_min=0):
        placed_at = now - placed
        promised = placed_at + promise_min * m
        delivered = promised + late_min * m if status == "delivered" else None
        return {
            "id": oid,
            "customer_id": cid,
            "restaurant": restaurant,
            "status": status,
            "items": items,
            "total": sum(q * p for _, q, p in items),
            "placed_at": placed_at,
            "promised_at": promised,
            "delivered_at": delivered,
        }

    return [
        order(
            "TMT-4521",
            "C1",
            "Biryani Junction",
            "delivered",
            [("Chicken Biryani", 1, 340), ("Raita", 1, 80)],
            2 * h,
            late_min=45,
        ),
        order("TMT-4522", "C1", "Chai & Chaat Co.", "delivered", [("Samosa Chaat", 2, 90)], 26 * h),
        order(
            "TMT-3001",
            "C1",
            "Dosa Darbar",
            "delivered",
            [("Masala Dosa", 2, 150)],
            72 * h,
            late_min=50,
        ),
        order(
            "TMT-5108",
            "C2",
            "Paneer Palace",
            "delivered",
            [("Paneer Butter Masala", 1, 320), ("Butter Naan", 3, 70), ("Gulab Jamun", 1, 120)],
            3 * h,
        ),
        order(
            "TMT-6230",
            "C3",
            "Slice of Napoli",
            "delivered",
            [("Margherita Pizza", 1, 449), ("Garlic Bread", 1, 150)],
            1 * h,
            late_min=10,
        ),
        order("TMT-6231", "C3", "Dosa Darbar", "delivered", [("Onion Uttapam", 1, 250)], 5 * h),
        order(
            "TMT-7001",
            "C4",
            "Tandoor Tales",
            "on_the_way",
            [("Tandoori Chicken", 1, 420), ("Laccha Paratha", 2, 60)],
            30 * m,
            promise_min=40,
        ),
        order(
            "TMT-7002", "C4", "Biryani Junction", "cancelled", [("Mutton Biryani", 1, 380)], 24 * h
        ),
        order(
            "TMT-8100", "C5", "Slice of Napoli", "delivered", [("Farmhouse Pizza", 1, 599)], 90 * m
        ),
        order(
            "TMT-8101", "C5", "Paneer Palace", "delivered", [("Dal Makhani", 1, 260)], 6 * 24 * h
        ),
        order(
            "TMT-8102", "C5", "Tandoor Tales", "delivered", [("Seekh Kebab", 1, 310)], 12 * 24 * h
        ),
        order(
            "TMT-8103",
            "C5",
            "Biryani Junction",
            "delivered",
            [("Veg Biryani", 1, 280)],
            20 * 24 * h,
        ),
        order(
            "TMT-8200",
            "C6",
            "Paneer Palace",
            "delivered",
            [("Shahi Paneer", 1, 340), ("Tandoori Roti", 4, 35)],
            2 * h,
        ),
    ]


async def reset_demo_data(now: datetime | None = None) -> dict[str, int]:
    """Wipe and re-seed the agent's database (timestamps relative to now)."""
    now = now or datetime.now(UTC)
    orders = _orders(now)
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        for table in (
            "escalations",
            "refunds",
            "order_items",
            "orders",
            "customers",
            "conversations",
        ):
            await conn.execute(f"delete from {S}.{table}")
        await conn.executemany(
            f"insert into {S}.customers (id, name, phone, email) values ($1, $2, $3, $4)",
            CUSTOMERS,
        )
        await conn.executemany(
            f"insert into {S}.orders (id, customer_id, restaurant, status, total_inr, placed_at,"
            " promised_at, delivered_at) values ($1, $2, $3, $4, $5, $6, $7, $8)",
            [
                (
                    o["id"],
                    o["customer_id"],
                    o["restaurant"],
                    o["status"],
                    o["total"],
                    o["placed_at"],
                    o["promised_at"],
                    o["delivered_at"],
                )
                for o in orders
            ],
        )
        await conn.executemany(
            f"insert into {S}.order_items (order_id, name, qty, price_inr) values ($1, $2, $3, $4)",
            [(o["id"], n, q, p) for o in orders for n, q, p in o["items"]],
        )
        # Arjun's three earlier refunds this month (the repeat-refunder scenario).
        await conn.executemany(
            f"insert into {S}.refunds (order_id, customer_id, amount_inr, reason, created_at)"
            " values ($1, 'C5', $2, 'cold food', $3)",
            [
                ("TMT-8101", 260, now - timedelta(days=6)),
                ("TMT-8102", 310, now - timedelta(days=12)),
                ("TMT-8103", 280, now - timedelta(days=20)),
            ],
        )
    return {"customers": len(CUSTOMERS), "orders": len(orders)}


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return digits[-10:]


async def find_customer(phone: str | None = None, email: str | None = None) -> dict | None:
    pool = await pg_pool.get()
    if phone:
        row = await pool.fetchrow(
            f"select * from {S}.customers where phone = $1", normalize_phone(phone)
        )
        if row:
            return dict(row)
    if email:
        row = await pool.fetchrow(
            f"select * from {S}.customers where lower(email) = lower($1)", email.strip()
        )
        if row:
            return dict(row)
    return None


async def recent_orders(customer_id: str, limit: int = 5) -> list[dict]:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        f"select o.*, r.amount_inr as refunded_inr from {S}.orders o"
        f" left join {S}.refunds r on r.order_id = o.id"
        " where o.customer_id = $1 order by o.placed_at desc limit $2",
        customer_id,
        limit,
    )
    return [dict(r) for r in rows]


async def get_order(order_id: str) -> dict | None:
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        f"select * from {S}.orders where upper(id) = upper($1)", order_id.strip()
    )
    if row is None:
        return None
    items = await pool.fetch(
        f"select name, qty, price_inr from {S}.order_items"
        " where order_id = $1 order by price_inr desc",
        row["id"],
    )
    refund = await pool.fetchrow(
        f"select amount_inr, created_at from {S}.refunds where order_id = $1", row["id"]
    )
    return {
        **dict(row),
        "items": [dict(i) for i in items],
        "refund": dict(refund) if refund else None,
    }


async def refunds_last_30_days(customer_id: str) -> int:
    pool = await pg_pool.get()
    return int(
        await pool.fetchval(
            f"select count(*) from {S}.refunds where customer_id = $1"
            " and created_at > now() - interval '30 days'",
            customer_id,
        )
    )


async def create_refund(order: dict, amount: float, reason: str, conversation_id: str) -> dict:
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        f"insert into {S}.refunds (order_id, customer_id, amount_inr, reason, conversation_id)"
        " values ($1, $2, $3, $4, $5) on conflict (order_id) do nothing returning id, created_at",
        order["id"],
        order["customer_id"],
        amount,
        reason,
        conversation_id,
    )
    return {"refund_id": str(row["id"])} if row else {}


async def create_escalation(
    order_id: str | None, customer_id: str | None, summary: str, conversation_id: str
) -> str:
    pool = await pg_pool.get()
    return str(
        await pool.fetchval(
            f"insert into {S}.escalations (order_id, customer_id, summary, conversation_id)"
            " values ($1, $2, $3, $4) returning id",
            order_id,
            customer_id,
            summary[:2000],
            conversation_id,
        )
    )


# --- conversations -------------------------------------------------------------------


async def load_conversation(conversation_id: str) -> dict | None:
    pool = await pg_pool.get()
    row = await pool.fetchrow(f"select * from {S}.conversations where id = $1", conversation_id)
    if row is None:
        return None
    return {
        "id": row["id"],
        "messages": json.loads(row["messages"]),
        "events": json.loads(row["events"]),
        "created_at": row["created_at"].isoformat(),
    }


async def save_conversation(conversation_id: str, messages: list, events: list) -> None:
    pool = await pg_pool.get()
    await pool.execute(
        f"insert into {S}.conversations (id, messages, events) values ($1, $2::jsonb, $3::jsonb)"
        " on conflict (id) do update set messages = excluded.messages, events = excluded.events,"
        " updated_at = now()",
        conversation_id,
        json.dumps(messages, default=str),
        json.dumps(events, default=str),
    )


def new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex[:16]}"
