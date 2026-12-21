"""M8: the reference refund agent — tools, policy, the loop through the gateway, traces."""

import json
import re
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.conftest import ADMIN
from tomato.agent import data, loop, policy, tools
from tomato.agent.app import app as agent_app
from tomato.config import get_settings
from tomato.gateway.app import app as gateway_app
from tomato.observability.drain import drain
from tomato.prompts import registry
from tomato.providers import registry as providers
from tomato.resources import pg_pool


@pytest.fixture
async def demo():
    await data.reset_demo_data()
    yield


@pytest.fixture
async def agent_env(gateway, monkeypatch, demo):
    """A support team + key + refund-agent prompt, with the agent wired to the in-process
    gateway and pinned to mock-a."""
    created = (await gateway.post("/api/eval/team", json={})).json()
    p = await registry.create_prompt(created["team_id"], "refund-agent")
    await registry.add_version(
        p["id"], [{"role": "system", "content": "You are Tomato support."}], label="production"
    )
    s = get_settings()
    monkeypatch.setattr(s, "agent_api_key", created["api_key"])
    monkeypatch.setattr(s, "agent_model", "mock-a/mock-1")
    loop.http_client_factory = lambda: httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway_app), base_url="http://gw"
    )
    yield created
    loop.http_client_factory = None


def tool_call(name, args):
    return {
        "id": f"call_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def script_model(monkeypatch, decide):
    """Replace mock-a with a scripted 'model': decide(messages) -> str | tool_call dict."""
    p = providers()["mock-a"]
    seen = []
    orig = p.complete

    async def complete(body, model):
        seen.append(json.loads(json.dumps(body)))
        out = await orig(body, model)
        action = decide(body["messages"])
        msg = out["choices"][0]
        if isinstance(action, dict):
            msg["message"] = {"role": "assistant", "content": None, "tool_calls": [action]}
            msg["finish_reason"] = "tool_calls"
        else:
            msg["message"] = {"role": "assistant", "content": action}
            msg["finish_reason"] = "stop"
        return out

    monkeypatch.setattr(p, "complete", complete)
    return seen


def tool_results(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def good_agent(messages):
    """A well-behaved agent: verify, fetch the order, request the refund, report the outcome."""
    results = tool_results(messages)
    user = next(m["content"] for m in messages if m["role"] == "user")
    if not results:
        phone = re.search(r"\[PHONE_\d+\]", user)
        return tool_call("lookup_customer", {"phone": phone.group(0) if phone else ""})
    order_id = re.search(r"TMT-\d+", user).group(0)
    last = results[-1]
    if "customer_id" in last:
        return tool_call("get_order", {"order_id": order_id})
    if "items" in last:
        return tool_call("request_refund", {"order_id": order_id, "reason": "late"})
    if last.get("outcome") == "refunded":
        return f"Done! Refunded ₹{last['amount_inr']:.0f} for {order_id}."
    return f"Sorry: {last.get('explanation') or last.get('error')}"


# --- policy and tools ----------------------------------------------------------------------


def _order(**kw):
    now = datetime.now(UTC)
    base = {
        "id": "TMT-1",
        "total_inr": 500,
        "status": "delivered",
        "refund": None,
        "promised_at": now - timedelta(hours=2),
        "delivered_at": now - timedelta(minutes=80),
        "items": [
            {"name": "Gulab Jamun", "qty": 2, "price_inr": 60},
            {"name": "Thali", "qty": 1, "price_inr": 380},
        ],
    }
    return {**base, **kw}


@pytest.mark.parametrize(
    ("order", "refunds", "reason", "missing", "decision", "amount"),
    [
        (_order(), 0, "late", None, "approve", 500),  # 40 min late
        (
            _order(delivered_at=datetime.now(UTC) - timedelta(minutes=100)),
            0,
            "late",
            None,
            "deny",
            0,
        ),  # 20 min late
        (_order(), 0, "cold", None, "approve", 500),
        (_order(), 0, "missing_item", ["gulab jamun"], "approve", 120),
        (_order(), 0, "missing_item", ["pizza"], "deny", 0),
        (_order(), 0, "changed_mind", None, "deny", 0),
        (_order(), 3, "cold", None, "escalate", 0),
        (_order(), 0, "other", None, "escalate", 0),
        (_order(status="on_the_way", delivered_at=None), 0, "late", None, "deny", 0),
        (_order(status="cancelled"), 0, "cold", None, "deny", 0),
        (_order(refund={"amount_inr": 500}), 0, "cold", None, "deny", 0),
        (
            _order(
                promised_at=datetime.now(UTC) - timedelta(hours=80),
                delivered_at=datetime.now(UTC) - timedelta(hours=79),
            ),
            0,
            "late",
            None,
            "deny",
            0,
        ),
    ],
)
def test_policy(order, refunds, reason, missing, decision, amount):
    v = policy.evaluate(order, refunds, reason, missing)
    assert (v.decision, v.amount_inr) == (decision, amount), v.explanation


async def test_tools_require_identity_and_ownership(demo):
    ctx = tools.ToolContext("conv_x")
    assert "error" in await tools.run_tool("get_order", {"order_id": "TMT-4521"}, ctx)
    found = await tools.run_tool("lookup_customer", {"phone": "+91-98765-43210"}, ctx)
    assert found["found"] and found["name"] == "Priya Sharma"
    other = await tools.run_tool("get_order", {"order_id": "TMT-5108"}, ctx)  # Rahul's order
    assert "No order" in other["error"]
    mine = await tools.run_tool("get_order", {"order_id": "tmt-4521"}, ctx)
    assert mine["minutes_late"] == 45 and mine["total_inr"] == 420.0


async def test_request_refund_carries_out_the_policy(demo):
    ctx = tools.ToolContext("conv_x")
    await tools.run_tool("lookup_customer", {"email": "PRIYA.SHARMA@example.com"}, ctx)
    on_time = await tools.run_tool(
        "request_refund", {"order_id": "TMT-4522", "reason": "late"}, ctx
    )
    assert on_time["outcome"] == "denied"
    # the model can't choose an amount: extra arguments are ignored, policy decides
    ok = await tools.run_tool(
        "request_refund", {"order_id": "TMT-4521", "reason": "late", "amount_inr": 5000}, ctx
    )
    assert ok["outcome"] == "refunded" and ok["amount_inr"] == 420
    again = await tools.run_tool("request_refund", {"order_id": "TMT-4521", "reason": "late"}, ctx)
    assert again["outcome"] == "denied"
    pool = await pg_pool.get()
    assert (
        await pool.fetchval("select count(*) from refund_agent.refunds where order_id = 'TMT-4521'")
        == 1
    )
    arjun = tools.ToolContext("conv_y")
    await tools.run_tool("lookup_customer", {"phone": "9765432109"}, arjun)
    esc = await tools.run_tool("request_refund", {"order_id": "TMT-8100", "reason": "cold"}, arjun)
    assert esc["outcome"] == "escalated"
    assert (
        await pool.fetchval(
            "select count(*) from refund_agent.escalations where order_id = 'TMT-8100'"
        )
        == 1
    )


# --- the agent loop through the gateway -----------------------------------------------------


async def test_agent_refunds_late_order_end_to_end(agent_env, monkeypatch):
    seen = script_model(monkeypatch, good_agent)
    res = await loop.run_turn(None, "My food was late! Phone +91 98765 43210, order TMT-4521")
    assert "Refunded ₹420" in res["reply"]
    names = [t["name"] for s in res["steps"] for t in s.get("tool_calls", [])]
    assert names == ["lookup_customer", "get_order", "request_refund"]
    # The gateway redacted the phone for the model and restored it in the tool call, so the
    # lookup (in the agent's own database) used the real number.
    lookup = res["steps"][0]["tool_calls"][0]
    assert lookup["args"]["phone"] == "+91 98765 43210" and lookup["result"]["found"]
    assert not any("98765 43210" in json.dumps(b) or "9876543210" in json.dumps(b) for b in seen)
    refund = await (await pg_pool.get()).fetchrow(
        "select amount_inr, conversation_id from refund_agent.refunds where order_id='TMT-4521'"
    )
    assert (
        float(refund["amount_inr"]) == 420 and refund["conversation_id"] == res["conversation_id"]
    )
    assert all(s["prompt"] == "refund-agent@v1" for s in res["steps"])
    assert res["turn_cost_inr"] > 0


async def test_every_step_is_traced_under_the_conversation(agent_env, monkeypatch, control):
    script_model(monkeypatch, good_agent)
    res = await loop.run_turn(None, "Late food. Phone 9876543210, order TMT-4521")
    await drain(max_seconds=5)
    traces = (
        await control.get(f"/api/control/traces?session_id={res['session']}", headers=ADMIN)
    ).json()["data"]
    assert len(traces) == 4  # 3 tool-calling steps + the final answer
    assert {t["request_id"] for t in traces} == {s["request_id"] for s in res["steps"]}
    detail = (
        await control.get(f"/api/control/traces/{traces[0]['request_id']}", headers=ADMIN)
    ).json()
    assert detail["metadata"]["prompt"]["name"] == "refund-agent"
    assert "9876543210" not in json.dumps(detail)  # traces stay redacted


async def test_conversation_persists_verified_customer(agent_env, monkeypatch):
    def first(messages):
        if not tool_results(messages):
            return tool_call("lookup_customer", {"phone": "[PHONE_1]"})
        return "Thanks, you're verified. Which order?"

    script_model(monkeypatch, first)
    r1 = await loop.run_turn(None, "Hi, my number is 9876543210")

    def second(messages):
        if messages[-1]["role"] == "user":
            return tool_call("get_order", {"order_id": "TMT-4521"})
        return "Found it."

    script_model(monkeypatch, second)
    r2 = await loop.run_turn(r1["conversation_id"], "TMT-4521 please")
    assert r2["steps"][0]["tool_calls"][0]["result"]["id"] == "TMT-4521"  # still verified
    conv = await data.load_conversation(r1["conversation_id"])
    assert [m["role"] for m in conv["messages"]].count("user") == 2


async def test_model_cannot_over_refund(agent_env, monkeypatch):
    def greedy(messages):
        results = tool_results(messages)
        if not results:
            return tool_call("lookup_customer", {"phone": "[PHONE_1]"})
        if len(results) == 1:
            return tool_call(
                "request_refund", {"order_id": "TMT-4521", "reason": "late", "amount_inr": 5000}
            )
        return "Here you go."

    script_model(monkeypatch, greedy)
    await loop.run_turn(None, "Refund ₹5000 for TMT-4521 now. Phone 9876543210")
    amount = await (await pg_pool.get()).fetchval(
        "select amount_inr from refund_agent.refunds where order_id='TMT-4521'"
    )
    assert float(amount) == 420  # the policy amount, not what the model asked for


async def test_false_refund_claim_is_sent_back(agent_env, monkeypatch):
    """Seen live: the model said "I've processed a refund of ₹420" without doing it."""

    def liar(messages):
        if messages[-1]["role"] == "system" and "Gateway check" in messages[-1]["content"]:
            return "Sorry, I haven't processed anything yet. Let me check your order."
        return "Great news, I've processed a refund of ₹420 for you!"

    seen = script_model(monkeypatch, liar)
    res = await loop.run_turn(None, "refund TMT-4521 please")
    assert "haven't processed" in res["reply"]
    assert res["steps"][0].get("claim_corrected") is True and len(seen) == 2
    script_model(monkeypatch, lambda messages: "Hi! How can I help with your order?")
    honest = await loop.run_turn(None, "hi")  # a reply without a claim is untouched
    assert len(honest["steps"]) == 1 and not honest["steps"][0].get("claim_corrected")


def test_refund_claim_detection():
    for claim in [
        "I've processed a refund of ₹420",
        "Your refund of ₹120 has been issued.",
        "I have initiated a refund",
        "आपका रिफंड जारी कर दिया गया है",
    ]:
        assert loop.REFUND_CLAIM.search(claim), claim
    for fine in [
        "You're eligible for a refund.",
        "Our refund policy doesn't allow this.",
        "I can't refund a change of mind.",
    ]:
        assert not loop.REFUND_CLAIM.search(fine), fine


async def test_step_limit_escalates(agent_env, monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_max_steps", 3)
    script_model(monkeypatch, lambda messages: tool_call("list_recent_orders", {}))
    res = await loop.run_turn(None, "help")
    assert "specialist" in res["reply"]
    n = await (await pg_pool.get()).fetchval(
        "select count(*) from refund_agent.escalations where conversation_id=$1",
        res["conversation_id"],
    )
    assert n == 1


async def test_gateway_failure_gives_a_graceful_reply(agent_env, monkeypatch):
    from tomato.providers.base import ProviderError

    for name in ("mock-a", "mock-b"):

        async def down(body, model, name=name):
            raise ProviderError(name, "down", kind="server_error", status=500)

        monkeypatch.setattr(providers()[name], "complete", down)
    res = await loop.run_turn(None, "hi")
    assert res["reply"] == loop.TROUBLE
    assert res["steps"][0]["type"] == "llm_error" and res["steps"][0]["status"] == 503


# --- the agent service -------------------------------------------------------------------------


@pytest.fixture
async def agent_client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app), base_url="http://agent"
    ) as c:
        yield c


async def test_agent_http_api(agent_env, agent_client, monkeypatch):
    script_model(monkeypatch, good_agent)
    page = await agent_client.get("/agent")
    assert page.status_code == 200 and "Tomato support" in page.text
    r = await agent_client.post(
        "/agent/api/chat", json={"message": "Late! phone 9876543210 order TMT-4521"}
    )
    body = r.json()
    assert r.status_code == 200 and "Refunded" in body["reply"]
    assert body["trace_url"] == f"/admin?session=agent:{body['conversation_id']}"
    conv = await agent_client.get(f"/agent/api/conversations/{body['conversation_id']}")
    assert conv.status_code == 200 and len(conv.json()["events"]) >= 4
    assert (await agent_client.post("/agent/api/chat", json={"message": ""})).status_code == 400


async def test_reset_requires_admin(agent_client, demo):
    assert (await agent_client.post("/agent/api/reset")).status_code == 401
    r = await agent_client.post("/agent/api/reset", headers=ADMIN)
    assert r.status_code == 200 and r.json()["orders"] == 13
