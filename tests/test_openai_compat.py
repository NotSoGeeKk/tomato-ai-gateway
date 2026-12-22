"""Adapter tests against replayed provider responses (shapes copied from live probes)."""

import json

import httpx
import pytest

from tomato.catalog import ModelSpec
from tomato.providers.base import ProviderError
from tomato.providers.openai_compat import (
    GEMINI_DUMMY_SIGNATURE,
    OpenAICompatProvider,
    Quirks,
    error_message,
)

MODEL = ModelSpec("p", "up-model", 1.0, 2.0, quality=50)
BODY = {"messages": [{"role": "user", "content": "where is order 4521?"}]}


def sse(*events) -> bytes:
    lines = []
    for e in events:
        if isinstance(e, str) and e.startswith(":"):
            lines.append(e)  # SSE comment
        else:
            lines.append("data: " + (e if isinstance(e, str) else json.dumps(e)))
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


def provider(handler, quirks: Quirks | None = None, captured: list | None = None):
    def wrapped(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(json.loads(request.content))
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
    return OpenAICompatProvider("p", "https://x/v1", "k", (MODEL,), quirks, client=client)


async def collect(p, body=BODY):
    return [c async for c in p.stream(body, MODEL)]


def chunk(delta=None, finish=None, usage=None, idx=0, **extra):
    c = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "up", **extra}
    c["choices"] = (
        []
        if delta is None and finish is None
        else [{"index": idx, "delta": delta or {}, "finish_reason": finish}]
    )
    if usage:
        c["usage"] = usage
    return c


USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


# --- streaming quirks -------------------------------------------------------------------


async def test_gemini_tool_call_without_index_and_stop_finish():
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_order", "arguments": '{"order_id":"4521"}'},
        "extra_content": {"google": {"thought_signature": "SIG"}},
    }
    body = sse(
        chunk({"role": "assistant", "tool_calls": [call]}, usage=USAGE),
        chunk({}, "stop", usage={**USAGE, "completion_tokens": 7, "total_tokens": 17}),
        "[DONE]",
    )
    p = provider(lambda r: httpx.Response(200, content=body))
    chunks = await collect(p)
    tc = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["index"] == 0 and tc["id"] == "call_1"
    assert tc["extra_content"]["google"]["thought_signature"] == "SIG"
    assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"
    # single usage chunk at the end, holding the LAST (cumulative) usage
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 7
    assert all("usage" not in c for c in chunks[:-1])


async def test_gemini_parallel_calls_get_distinct_indexes():
    a = {"id": "a", "function": {"name": "f", "arguments": "{}"}}
    b = {"id": "b", "function": {"name": "g", "arguments": "{}"}}
    body = sse(chunk({"tool_calls": [a]}), chunk({"tool_calls": [b]}), chunk({}, "stop"), "[DONE]")
    chunks = await collect(provider(lambda r: httpx.Response(200, content=body)))
    idx = [c["choices"][0]["delta"]["tool_calls"][0]["index"] for c in chunks[:2]]
    assert idx == [0, 1]


async def test_openrouter_comments_reasoning_and_duplicate_finish():
    body = sse(
        ": OPENROUTER PROCESSING",
        chunk({"role": "assistant", "content": "", "reasoning": "thinking..."}),
        chunk({"reasoning": "more thinking", "reasoning_details": [{}]}),
        chunk({"content": "Hello"}),
        chunk({}, "stop"),
        chunk({}, "stop", usage={**USAGE, "cost": 0.0001}),
        "[DONE]",
    )
    chunks = await collect(provider(lambda r: httpx.Response(200, content=body)))
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert all("reasoning" not in d and "reasoning_details" not in d for d in deltas)
    finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert finishes.count("stop") == 1
    assert chunks[-1]["usage"]["cost_usd"] == 0.0001


async def test_groq_double_usage_collapses_to_one():
    body = sse(
        chunk({"role": "assistant", "content": "", "channel": "analysis"}),
        chunk({"content": "OK"}),
        chunk({}, "stop", x_groq={"usage": USAGE}, usage=USAGE),
        chunk(usage=USAGE),
        "[DONE]",
    )
    chunks = await collect(provider(lambda r: httpx.Response(200, content=body)))
    assert sum(1 for c in chunks if "usage" in c) == 1
    assert "channel" not in chunks[0]["choices"][0]["delta"]


async def test_missing_usage_is_estimated():
    body = sse(chunk({"content": "some answer text"}), chunk({}, "stop"), "[DONE]")
    chunks = await collect(provider(lambda r: httpx.Response(200, content=body)))
    assert chunks[-1]["usage"]["estimated"] is True
    assert chunks[-1]["usage"]["completion_tokens"] > 0


async def test_error_inside_200_stream_raises():
    body = sse(chunk({"content": "par"}), {"error": {"message": "overloaded", "code": 502}})
    p = provider(lambda r: httpx.Response(200, content=body))
    with pytest.raises(ProviderError) as ei:
        await collect(p)
    assert ei.value.kind == "server_error" and "overloaded" in ei.value.message


# --- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [
        (429, "rate_limited", True),
        (503, "server_error", True),
        (404, "provider_config", False),
        (401, "provider_config", False),
        (400, "bad_request", False),
    ],
)
async def test_status_mapping(status, kind, retryable):
    p = provider(lambda r: httpx.Response(status, json={"error": {"message": "nope"}}))
    for call in (p.complete(BODY, MODEL), collect(p)):
        with pytest.raises(ProviderError) as ei:
            await call
        assert (ei.value.kind, ei.value.retryable, ei.value.message) == (kind, retryable, "nope")


async def test_timeout_and_connection_errors():
    def boom(exc):
        def h(r):
            raise exc

        return h

    p = provider(boom(httpx.ReadTimeout("slow")))
    with pytest.raises(ProviderError) as ei:
        await p.complete(BODY, MODEL)
    assert ei.value.kind == "timeout" and ei.value.retryable
    p = provider(boom(httpx.ConnectError("down")))
    with pytest.raises(ProviderError) as ei:
        await collect(p)
    assert ei.value.kind == "connection"


def test_gemini_error_envelope_message():
    assert error_message('[{"error": {"code": 404, "message": "gone"}}]') == "gone"
    assert error_message("plain text") == "plain text"


# --- request building -------------------------------------------------------------------


async def test_payload_cleaning_and_defaults():
    captured: list = []
    ok = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi", "reasoning": "x"},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE,
    }
    model = ModelSpec("p", "up-model", 1, 2, quality=1, default_params={"reasoning_effort": "low"})
    p = provider(
        lambda r: httpx.Response(200, json=ok), Quirks(drop_params=frozenset({"seed"})), captured
    )
    body = {
        "model": "auto",
        "seed": 1,
        "temperature": 0.1,
        "unknown_param": 1,
        "stream": False,
        "messages": [
            {"role": "developer", "content": "x", "weird": 1},
            {"role": "user", "content": "hi"},
        ],
    }
    out = await p.complete(body, model)
    sent = captured[0]
    assert sent["model"] == "up-model" and sent["temperature"] == 0.1
    assert "seed" not in sent and "unknown_param" not in sent and "stream" not in sent
    assert sent["reasoning_effort"] == "low"
    assert sent["messages"][0] == {"role": "system", "content": "x"}
    assert "reasoning" not in out["choices"][0]["message"]
    assert out["model"] == "p/up-model"


async def test_client_params_override_model_defaults():
    captured: list = []
    ok = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": USAGE}
    model = ModelSpec("p", "m", 1, 2, quality=1, default_params={"reasoning_effort": "low"})
    p = provider(lambda r: httpx.Response(200, json=ok), captured=captured)
    await p.complete({**BODY, "reasoning_effort": "high"}, model)
    assert captured[0]["reasoning_effort"] == "high"


async def test_stream_always_requests_usage():
    captured: list = []
    p = provider(lambda r: httpx.Response(200, content=sse("[DONE]")), captured=captured)
    await collect(p, {**BODY, "stream": True})
    assert captured[0]["stream_options"] == {"include_usage": True}


TOOL_TURN = [
    {"role": "user", "content": "order 1?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
                "extra_content": {"google": {"thought_signature": "REAL"}},
            },
        ],
    },
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "{}"},
]


async def test_gemini_keeps_and_injects_thought_signatures():
    captured: list = []
    ok = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": USAGE}
    p = provider(lambda r: httpx.Response(200, json=ok), Quirks(gemini_signatures=True), captured)
    await p.complete({"messages": TOOL_TURN}, MODEL)
    sent = captured[0]["messages"]
    assert sent[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "REAL"
    sig = sent[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
    assert sig == GEMINI_DUMMY_SIGNATURE


async def test_other_providers_strip_extra_content():
    captured: list = []
    ok = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": USAGE}
    p = provider(lambda r: httpx.Response(200, json=ok), captured=captured)
    await p.complete({"messages": TOOL_TURN}, MODEL)
    assert all(
        "extra_content" not in tc
        for m in captured[0]["messages"]
        for tc in m.get("tool_calls") or []
    )


async def test_non_stream_tool_calls_fix_finish_reason():
    raw = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}],
                },
            }
        ]
    }
    p = provider(lambda r: httpx.Response(200, json=raw))
    out = await p.complete(BODY, MODEL)
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["choices"][0]["message"]["tool_calls"][0]["type"] == "function"
    assert out["usage"]["estimated"] is True


async def test_extra_body_is_sent():
    captured: list = []
    ok = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": USAGE}
    quirks = Quirks(extra_body={"provider": {"ignore": ["BadHost"]}})
    p = provider(lambda r: httpx.Response(200, json=ok), quirks, captured)
    await p.complete(BODY, MODEL)
    assert captured[0]["provider"] == {"ignore": ["BadHost"]}


def test_openrouter_registered_with_host_exclusions(monkeypatch):
    from tomato.config import get_settings
    from tomato.providers import registry

    monkeypatch.setattr(get_settings(), "openrouter_api_key", "k")
    registry.cache_clear()
    try:
        assert registry()["openrouter"].quirks.extra_body == {"provider": {"ignore": ["CoreWeave"]}}
    finally:
        monkeypatch.undo()
        registry.cache_clear()


async def test_malformed_api_key_is_a_config_error_not_a_network_error():
    def raise_local(request):
        raise httpx.LocalProtocolError("Illegal header value b'Bearer k\\n'")

    p = provider(raise_local)
    with pytest.raises(ProviderError) as ei:
        await p.complete(BODY, MODEL)
    assert ei.value.kind == "provider_config" and "API key" in ei.value.message
