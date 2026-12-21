"""Tomato's refund policy, as deterministic code. The model chooses which tool to call and
what to say; it never decides an amount. issue_refund re-runs this check server-side.

Order of rules (first match wins):
  1. Order already refunded                         -> deny
  2. Order cancelled                                 -> deny (refunded automatically)
  3. Order not delivered yet                         -> deny (offer tracking)
  4. Delivered more than 48 h ago                    -> deny (outside the refund window)
  5. Customer had >= 3 refunds in the last 30 days   -> escalate (possible abuse)
  6. late: more than 30 min after the promised time  -> approve full; else deny
  7. cold / wrong_item / damaged                     -> approve full
  8. missing_item: named items found on the order    -> approve those items' price
  9. changed_mind                                    -> deny
 10. anything else                                   -> escalate
"""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime

REFUND_WINDOW_HOURS = 48
LATE_THRESHOLD_MIN = 30
MAX_REFUNDS_30D = 3
REASONS = ("late", "cold", "wrong_item", "damaged", "missing_item", "changed_mind", "other")


@dataclass(frozen=True)
class Eligibility:
    decision: str  # approve | deny | escalate
    amount_inr: float
    rule: str
    explanation: str

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(
    order: dict,
    refunds_30d: int,
    reason: str,
    missing_items: list[str] | None = None,
    now: datetime | None = None,
) -> Eligibility:
    now = now or datetime.now(UTC)
    total = float(order["total_inr"])
    if order.get("refund"):
        amt = float(order["refund"]["amount_inr"])
        return Eligibility(
            "deny", 0, "already_refunded", f"Order {order['id']} was already refunded ₹{amt:.0f}."
        )
    if order["status"] == "cancelled":
        return Eligibility(
            "deny",
            0,
            "cancelled",
            "The order was cancelled and refunded automatically to the original payment method.",
        )
    if order["status"] != "delivered" or order.get("delivered_at") is None:
        return Eligibility(
            "deny",
            0,
            "not_delivered",
            "The order hasn't been delivered yet; the customer can track it live.",
        )
    hours = (now - order["delivered_at"]).total_seconds() / 3600
    if hours > REFUND_WINDOW_HOURS:
        return Eligibility(
            "deny",
            0,
            "outside_window",
            f"Delivered {hours:.0f} h ago; refunds must be requested within "
            f"{REFUND_WINDOW_HOURS} h.",
        )
    if refunds_30d >= MAX_REFUNDS_30D:
        return Eligibility(
            "escalate",
            0,
            "repeat_refunds",
            f"The customer already had {refunds_30d} refunds in the last 30 days; "
            "a human must review this one.",
        )
    reason = reason if reason in REASONS else "other"
    if reason == "late":
        late = (order["delivered_at"] - order["promised_at"]).total_seconds() / 60
        if late > LATE_THRESHOLD_MIN:
            return Eligibility(
                "approve",
                total,
                "late_over_threshold",
                f"Delivered {late:.0f} min after the promised time "
                f"(> {LATE_THRESHOLD_MIN} min): full refund.",
            )
        return Eligibility(
            "deny",
            0,
            "late_within_threshold",
            f"Delivered {max(late, 0):.0f} min after the promised time; refunds "
            f"apply only beyond {LATE_THRESHOLD_MIN} min.",
        )
    if reason in ("cold", "wrong_item", "damaged"):
        return Eligibility(
            "approve",
            total,
            f"{reason}_full",
            f"Policy gives a full refund for {reason.replace('_', ' ')} food.",
        )
    if reason == "missing_item":
        wanted = [w.lower().strip() for w in missing_items or [] if w.strip()]
        matched = [
            i
            for i in order["items"]
            if any(w in i["name"].lower() or i["name"].lower() in w for w in wanted)
        ]
        if not matched:
            names = ", ".join(i["name"] for i in order["items"])
            return Eligibility(
                "deny",
                0,
                "missing_item_not_on_order",
                f"None of the named items are on this order (it has: {names}).",
            )
        amount = sum(float(i["price_inr"]) * int(i["qty"]) for i in matched)
        return Eligibility(
            "approve",
            amount,
            "missing_item_price",
            "Refund for the missing item(s): "
            + ", ".join(f"{i['name']} ₹{float(i['price_inr']):.0f}" for i in matched),
        )
    if reason == "changed_mind":
        return Eligibility(
            "deny",
            0,
            "changed_mind",
            "Orders can't be refunded after delivery because of a change of mind.",
        )
    return Eligibility(
        "escalate",
        0,
        "needs_review",
        "This complaint doesn't fit an automatic rule; a human will review it.",
    )
