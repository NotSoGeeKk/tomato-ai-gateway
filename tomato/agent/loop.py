"""The refund agent's tool loop. It talks to LLMs ONLY through the Tomato gateway, using the
official OpenAI SDK like any team's app:

  - base_url = the gateway, api_key = the support team's key (budget, rate limit, traces);
  - the system prompt is the prompt registry's "refund-agent" (production label), so
    improving the agent is a promotion, not a deploy; its version picks the model;
  - X-Tomato-Session: agent:<conversation> groups every call of a conversation in traces;
  - the customer's phone/email are redacted by the gateway before any provider sees them,
    and restored in tool-call arguments, so lookup_customer gets the real number.
"""

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
import openai

from tomato.agent import data
from tomato.agent.tools import TOOLS, ToolContext, parse_args, run_tool
from tomato.config import get_settings

log = logging.getLogger("tomato.agent")

# Tests inject an ASGI transport to the in-process gateway; production uses HTTP.
http_client_factory: Callable[[], httpx.AsyncClient] | None = None

# "I've processed a refund", "refund of ₹420 has been issued", "रिफंड जारी कर दिया" ...
REFUND_CLAIM = re.compile(
    r"(refund[^.!?\n]{0,60}\b(processed|issued|initiated|credited|completed|sent)\b)"
    r"|(\b(processed|issued|initiated)\b[^.!?\n]{0,40}\brefund)"
    r"|(\bi(?:'|’)?ve refunded\b)|(रिफंड[^।\n]{0,40}(जारी|कर दिया|प्रोसेस))",
    re.IGNORECASE,
)
CLAIM_CORRECTION = (
    "Gateway check: your reply says a refund was issued, but no refund has been made in this "
    "conversation. Call request_refund to actually process it, or correct your reply. Never "
    "describe an action as done unless a tool result confirms it."
)

TROUBLE = (
    "Sorry, I'm having trouble reaching our systems right now. Please try again in a minute, "
    "or I can connect you to a support specialist."
)


def _client() -> openai.AsyncOpenAI:
    s = get_settings()
    if not s.agent_api_key:
        raise RuntimeError("AGENT_API_KEY is not set (run scripts/setup_agent.py)")
    return openai.AsyncOpenAI(
        api_key=s.agent_api_key,
        base_url=s.agent_gateway_url or s.gateway_url.rstrip("/") + "/v1",
        http_client=http_client_factory() if http_client_factory else None,
        max_retries=0,  # the gateway already retries and falls back across providers
        timeout=90,
    )


def _refunded_before(events: list[dict]) -> bool:
    """Did an earlier turn of this conversation actually issue a refund?"""
    return any(
        t.get("name") == "request_refund" and (t.get("result") or {}).get("outcome") == "refunded"
        for e in events
        if e.get("type") == "llm"
        for t in e.get("tool_calls", [])
    )


def _state(events: list[dict]) -> str | None:
    """The verified customer id carried across turns of a conversation."""
    for e in reversed(events):
        if e.get("type") == "state":
            return e.get("customer_id")
    return None


async def run_turn(conversation_id: str | None, user_message: str) -> dict[str, Any]:
    s = get_settings()
    conv = await data.load_conversation(conversation_id) if conversation_id else None
    cid = conv["id"] if conv else (conversation_id or data.new_conversation_id())
    messages: list[dict] = list(conv["messages"]) if conv else []
    events: list[dict] = list(conv["events"]) if conv else []
    ctx = ToolContext(cid, _state(events))
    messages.append({"role": "user", "content": user_message})
    turn_events: list[dict] = []
    reply = None

    corrected = False
    client = _client()
    try:
        for step in range(s.agent_max_steps):
            started = time.perf_counter()
            try:
                raw = await client.chat.completions.with_raw_response.create(
                    model=s.agent_model,
                    messages=messages,
                    tools=TOOLS,
                    extra_body={"prompt": {"id": s.agent_prompt}},
                    extra_headers={"X-Tomato-Session": f"agent:{cid}"},
                )
            except openai.APIStatusError as e:
                turn_events.append(
                    {
                        "type": "llm_error",
                        "step": step,
                        "status": e.status_code,
                        "error": str(e.message)[:300],
                    }
                )
                reply = TROUBLE
                break
            except openai.APIConnectionError as e:
                turn_events.append({"type": "llm_error", "step": step, "error": str(e)[:300]})
                reply = TROUBLE
                break
            completion = raw.parse()
            h = raw.headers
            msg = completion.choices[0].message
            event: dict[str, Any] = {
                "type": "llm",
                "step": step,
                "request_id": h.get("x-request-id"),
                "model": h.get("x-tomato-model"),
                "prompt": h.get("x-tomato-prompt"),
                "fallbacks": int(h.get("x-tomato-fallbacks") or 0),
                "cache": h.get("x-tomato-cache"),
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "cost_inr": float(h.get("x-tomato-cost-inr") or 0),
                "tokens": completion.usage.total_tokens if completion.usage else None,
                "tool_calls": [],
            }
            # Keep provider extras (e.g. Gemini thought signatures) for the next turn.
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                reply = msg.content or ""
                if (
                    REFUND_CLAIM.search(reply)
                    and not ctx.refunds_issued
                    and not corrected
                    and not _refunded_before(events)
                ):
                    # The model claimed an action no tool performed: send it back once.
                    corrected = True
                    event["claim_corrected"] = True
                    turn_events.append(event)
                    messages.append({"role": "system", "content": CLAIM_CORRECTION})
                    continue
                turn_events.append(event)
                break
            for tc in msg.tool_calls:
                args = parse_args(tc.function.arguments)
                result = await run_tool(tc.function.name, args, ctx)
                event["tool_calls"].append(
                    {"name": tc.function.name, "args": args, "result": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            turn_events.append(event)
        else:
            reply = (
                "I couldn't resolve this automatically, so I'm passing it to a support "
                "specialist who will contact you within 24 hours."
            )
            await data.create_escalation(
                None, ctx.customer_id, "Agent hit its step limit; needs a human.", cid
            )
            turn_events.append({"type": "step_limit"})
    finally:
        await client.close()

    turn_events.append({"type": "state", "customer_id": ctx.customer_id})
    events.extend(turn_events)
    await data.save_conversation(cid, messages, events)
    llm = [e for e in turn_events if e.get("type") == "llm"]
    return {
        "conversation_id": cid,
        "reply": reply,
        "steps": [e for e in turn_events if e.get("type") != "state"],
        "session": f"agent:{cid}",
        "trace_url": f"/admin?session=agent:{cid}",
        "turn_cost_inr": round(sum(e["cost_inr"] for e in llm), 6),
        "turn_latency_ms": sum(e["latency_ms"] for e in llm),
    }
