"""The agent's tools: OpenAI function schemas + their (server-side) implementations.

Safety properties enforced here, not in the prompt:
  - Identity first: order tools only work after lookup_customer verified the caller by phone
    or email, and only for that customer's own orders.
  - Money only through policy: request_refund evaluates the policy and carries out its result
    in one step. The model never supplies an amount, and there is no gap between "eligible"
    and "refunded" in which it could claim a refund it never made (seen live with a
    separate check/issue pair). One refund per order.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from tomato.agent import data, policy

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Find and verify the customer by the phone number or email they gave. "
            "Required before any order can be discussed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "phone": {
                        "type": "string",
                        "description": "Phone number exactly as the customer wrote it",
                    },
                    "email": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_recent_orders",
            "description": "The verified customer's most recent orders.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Details of one of the verified customer's orders: items, prices, "
            "status, promised and actual delivery times, any refund.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_refund",
            "description": "Apply Tomato's refund policy to an order AND carry out the result: "
            "issues the refund (amount set by policy), denies it with the reason, or escalates "
            "to a human. Call this whenever the customer wants their money back; the outcome "
            "it returns is the only source of truth for what happened.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string", "enum": list(policy.REASONS)},
                    "missing_items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "For reason=missing_item: names of the missing items",
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Hand the case to a human support agent with a short summary.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime):
        return v.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


class ToolContext:
    def __init__(self, conversation_id: str, customer_id: str | None = None) -> None:
        self.conversation_id = conversation_id
        self.customer_id = customer_id  # set once identity is verified
        self.refunds_issued: list[str] = []  # order ids refunded during this turn


async def _own_order(ctx: ToolContext, order_id: str) -> dict | str:
    if not ctx.customer_id:
        return "Verify the customer first with lookup_customer (phone or email)."
    order = await data.get_order(order_id or "")
    if order is None or order["customer_id"] != ctx.customer_id:
        return f"No order {order_id!r} found for this customer."
    return order


async def run_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    try:
        return _jsonable(await _dispatch(name, args, ctx))
    except Exception as e:  # noqa: BLE001 - a tool failure is reported to the model, not raised
        return {"error": f"{type(e).__name__}: {e}"[:300]}


async def _dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if name == "lookup_customer":
        c = await data.find_customer(args.get("phone"), args.get("email"))
        if c is None:
            return {"found": False, "message": "No customer with that phone or email."}
        ctx.customer_id = c["id"]
        return {
            "found": True,
            "customer_id": c["id"],
            "name": c["name"],
            "phone": c["phone"],
            "email": c["email"],
            "refunds_last_30_days": await data.refunds_last_30_days(c["id"]),
        }

    if name == "list_recent_orders":
        if not ctx.customer_id:
            return {"error": "Verify the customer first with lookup_customer."}
        orders = await data.recent_orders(ctx.customer_id)
        return {
            "orders": [
                {
                    k: o[k]
                    for k in (
                        "id",
                        "restaurant",
                        "status",
                        "total_inr",
                        "placed_at",
                        "refunded_inr",
                    )
                }
                for o in orders
            ]
        }

    if name == "get_order":
        order = await _own_order(ctx, args.get("order_id", ""))
        if isinstance(order, str):
            return {"error": order}
        late = None
        if order["delivered_at"]:
            late = round((order["delivered_at"] - order["promised_at"]).total_seconds() / 60)
        return {
            **{
                k: order[k]
                for k in (
                    "id",
                    "restaurant",
                    "status",
                    "total_inr",
                    "items",
                    "placed_at",
                    "promised_at",
                    "delivered_at",
                    "refund",
                )
            },
            "minutes_late": late,
        }

    if name == "request_refund":
        order = await _own_order(ctx, args.get("order_id", ""))
        if isinstance(order, str):
            return {"error": order}
        reason = args.get("reason", "other")
        verdict = policy.evaluate(
            order,
            await data.refunds_last_30_days(order["customer_id"]),
            reason,
            args.get("missing_items"),
        )
        if verdict.decision == "approve":
            made = await data.create_refund(order, verdict.amount_inr, reason, ctx.conversation_id)
            if not made:
                return {"outcome": "denied", "explanation": "This order was already refunded."}
            ctx.refunds_issued.append(order["id"])
            return {
                "outcome": "refunded",
                "order_id": order["id"],
                "amount_inr": verdict.amount_inr,
                "refund_id": made["refund_id"],
                "explanation": verdict.explanation,
                "message": "Refund issued to the original payment method (3-5 working days).",
            }
        if verdict.decision == "escalate":
            ticket = await data.create_escalation(
                order["id"],
                ctx.customer_id,
                f"{reason}: {verdict.explanation}",
                ctx.conversation_id,
            )
            return {
                "outcome": "escalated",
                "ticket_id": ticket,
                "explanation": verdict.explanation,
                "message": "A support specialist will contact the customer within 24 hours.",
            }
        return {"outcome": "denied", "explanation": verdict.explanation}

    if name == "escalate_to_human":
        order_id = args.get("order_id")
        if order_id:
            own = await _own_order(ctx, order_id)
            order_id = None if isinstance(own, str) else own["id"]
        ticket = await data.create_escalation(
            order_id, ctx.customer_id, str(args.get("summary", "")), ctx.conversation_id
        )
        return {
            "escalated": True,
            "ticket_id": ticket,
            "message": "A support specialist will contact the customer within 24 hours.",
        }

    return {"error": f"Unknown tool {name!r}."}


def parse_args(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}
