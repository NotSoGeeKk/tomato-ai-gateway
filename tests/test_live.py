"""Live tests against real providers, through the gateway, using the official OpenAI SDK.

Run: RUN_LIVE=1 uv run pytest tests/test_live.py -v
A model that returns 429 (free-tier quota) is skipped, not failed: that's the provider's
limit, and fallback for it is covered by the chaos tests.
"""

import json

import httpx
import openai
import pytest

from tomato.gateway.app import app as gateway_app
from tomato.providers import available_models

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up a Tomato food order by its id",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]
ASK = [
    {"role": "system", "content": "You are a support agent. Use tools to look up orders."},
    {"role": "user", "content": "Where is my order 4521?"},
]
TOOL_RESULT = json.dumps({"order_id": "4521", "status": "out_for_delivery", "eta_min": 12})

MODEL_IDS = [m.id for m in available_models()]


@pytest.fixture
async def sdk(team_key):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app), timeout=90)
    yield openai.AsyncOpenAI(
        api_key=team_key, base_url="http://gw/v1", http_client=http, max_retries=0
    )
    await http.aclose()


async def call(coro):
    try:
        return await coro
    except openai.APIStatusError as e:
        if "quota" in str(e).lower() or "rate" in str(e).lower() or e.status_code == 429:
            pytest.skip(f"provider quota/rate limit: {str(e)[:120]}")
        raise


def served_by(raw) -> str:
    return raw.headers["x-tomato-model"]


@pytest.mark.parametrize("model", MODEL_IDS)
async def test_plain_completion(sdk, model):
    raw = await call(
        sdk.chat.completions.with_raw_response.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the word: pong"}],
            max_tokens=300,
        )
    )
    resp = raw.parse()
    if served_by(raw) != model:
        pytest.skip(f"{model} unavailable, served by {served_by(raw)} (fallback works)")
    assert "pong" in (resp.choices[0].message.content or "").lower()
    assert resp.usage.prompt_tokens > 0 and resp.usage.completion_tokens > 0


@pytest.mark.parametrize("model", MODEL_IDS)
async def test_stream_tool_call_then_answer(sdk, model):
    """Full agent turn: streamed tool call -> we run the tool -> model answers."""
    stream = await call(
        sdk.chat.completions.create(
            model=model,
            messages=ASK,
            tools=TOOLS,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=400,
        )
    )
    calls: dict[int, dict] = {}
    finish, usage, served = None, None, None
    async for chunk in stream:
        served = chunk.model
        if chunk.usage:
            usage = chunk.usage
        for ch in chunk.choices:
            finish = ch.finish_reason or finish
            for tc in ch.delta.tool_calls or []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": "", "extra": None})
                slot["id"] = tc.id or slot["id"]
                slot["name"] += (tc.function.name or "") if tc.function else ""
                slot["args"] += (tc.function.arguments or "") if tc.function else ""
                extra = (tc.model_extra or {}).get("extra_content")
                slot["extra"] = extra or slot["extra"]
    if served != model:
        pytest.skip(f"{model} unavailable, served by {served}")
    assert finish == "tool_calls", f"finish={finish}"
    assert calls[0]["name"] == "get_order"
    assert json.loads(calls[0]["args"])["order_id"] == "4521"
    assert usage and usage.total_tokens > 0

    tool_call = {
        "id": calls[0]["id"],
        "type": "function",
        "function": {"name": "get_order", "arguments": calls[0]["args"]},
    }
    if calls[0]["extra"]:
        tool_call["extra_content"] = calls[0]["extra"]  # Gemini thought signature
    follow = ASK + [
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": TOOL_RESULT},
    ]
    resp = await call(
        sdk.chat.completions.create(model=model, messages=follow, tools=TOOLS, max_tokens=400)
    )
    text = (resp.choices[0].message.content or "").lower()
    assert "12" in text or "deliver" in text, text


async def test_cross_provider_tool_history(sdk):
    """A tool call made by one provider, continued on another (what happens on fallback).
    Gemini needs a thought signature it never issued; the adapter injects the placeholder."""
    providers = {m.split("/")[0] for m in MODEL_IDS}
    if not {"groq", "gemini"} <= providers:
        pytest.skip("needs groq and gemini")
    history = ASK + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_from_groq",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": '{"order_id":"4521"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_from_groq", "content": TOOL_RESULT},
    ]
    for model in ("gemini/gemini-3.5-flash-lite", "groq/openai/gpt-oss-120b"):
        raw = await call(
            sdk.chat.completions.with_raw_response.create(
                model=model, messages=history, tools=TOOLS, max_tokens=400
            )
        )
        assert served_by(raw) == model
        assert raw.parse().choices[0].message.content


async def test_chaos_with_real_providers(sdk):
    for failing in ("groq", "gemini"):
        raw = await call(
            sdk.chat.completions.with_raw_response.create(
                model="auto",
                messages=[{"role": "user", "content": "Say hi"}],
                max_tokens=200,
                extra_headers={"X-Tomato-Chaos": f"fail-provider={failing}"},
            )
        )
        assert raw.http_response.status_code == 200
        assert raw.headers["x-tomato-provider"] != failing
