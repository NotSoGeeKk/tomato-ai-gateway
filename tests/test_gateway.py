import json

import httpx
import openai
import pytest

from tomato.config import get_settings
from tomato.gateway.app import app as gateway_app
from tomato.providers.base import ProviderError

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]


def sse_events(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


# --- test hooks -----------------------------------------------------------------------


async def test_eval_team_returns_key(gateway):
    r = await gateway.post(
        "/api/eval/team", json={"rpm": 5, "budget_inr": 1.5, "blocked_topics": ["crypto"]}
    )
    assert r.status_code == 200
    assert r.json()["api_key"].startswith("tmt_")


async def test_eval_team_accepts_empty_body(gateway):
    r = await gateway.post("/api/eval/team")
    assert r.status_code == 200 and "api_key" in r.json()


async def test_eval_providers(gateway):
    r = await gateway.get("/api/eval/providers")
    assert r.json() == {"providers": ["mock-a", "mock-b"]}


async def test_eval_hooks_disabled_returns_404(gateway, monkeypatch):
    monkeypatch.setattr(get_settings(), "enable_eval_hooks", False)
    assert (await gateway.get("/api/eval/providers")).status_code == 404
    assert (await gateway.post("/api/eval/team", json={})).status_code == 404


# --- auth ------------------------------------------------------------------------------


async def test_missing_key_is_401_openai_shape(gateway):
    r = await gateway.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"


async def test_bad_key_is_401(gateway):
    r = await gateway.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer tmt_nope"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 401


async def test_invalid_body_is_400(gateway, auth):
    r = await gateway.post("/v1/chat/completions", headers=auth, json={"model": "auto"})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "messages"


# --- chat ------------------------------------------------------------------------------


async def test_non_stream_auto(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hello there"}],
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["object"] == "chat.completion"
    assert "hello there" in data["choices"][0]["message"]["content"]
    assert data["usage"]["total_tokens"] > 0
    assert r.headers["x-tomato-provider"] in {"mock-a", "mock-b"}


async def test_stream_ends_with_done_and_hides_usage_by_default(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "stream me please"}],
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert "stream me please" in text
    assert all("usage" not in c for c in chunks)


async def test_stream_include_usage(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "count me"}],
        },
    )
    events = sse_events(r.text)
    assert events[-2]["choices"] == [] and events[-2]["usage"]["total_tokens"] > 0


async def test_tool_call_non_stream(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "auto",
            "tools": TOOLS,
            "messages": [{"role": "user", "content": "where is order 4521?"}],
        },
    )
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order"
    assert json.loads(call["function"]["arguments"]) == {"order_id": "4521"}


# --- routing + chaos -----------------------------------------------------------------


async def test_pinned_model(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "mock-b/mock-1",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.headers["x-tomato-provider"] == "mock-b"


@pytest.mark.parametrize("stream", [False, True])
async def test_chaos_falls_back(gateway, auth, stream):
    r = await gateway.post(
        "/v1/chat/completions",
        headers={**auth, "X-Tomato-Chaos": "fail-provider=mock-a"},
        json={
            "model": "mock-a/mock-1",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert r.headers["x-tomato-fallbacks"] == "1"


async def test_chaos_all_providers_is_503(gateway, auth):
    r = await gateway.post(
        "/v1/chat/completions",
        headers={**auth, "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "all_providers_failed"


# --- contract: the official OpenAI SDK works against the gateway ----------------------


@pytest.fixture
async def sdk(team_key):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app))
    client = openai.AsyncOpenAI(api_key=team_key, base_url="http://gw/v1", http_client=http)
    yield client
    await http.aclose()


async def test_openai_sdk_non_stream(sdk):
    resp = await sdk.chat.completions.create(
        model="auto", messages=[{"role": "user", "content": "sdk hello"}]
    )
    assert "sdk hello" in resp.choices[0].message.content
    assert resp.usage.prompt_tokens > 0


async def test_openai_sdk_stream_with_tools(sdk):
    stream = await sdk.chat.completions.create(
        model="auto",
        stream=True,
        tools=TOOLS,
        messages=[{"role": "user", "content": "check order 991"}],
    )
    name, args, finish = "", "", None
    async for chunk in stream:
        for tc in chunk.choices[0].delta.tool_calls or []:
            name += tc.function.name or ""
            args += tc.function.arguments or ""
        finish = chunk.choices[0].finish_reason or finish
    assert name == "get_order" and json.loads(args) == {"order_id": "991"}
    assert finish == "tool_calls"


async def test_openai_sdk_models(sdk):
    ids = [m.id async for m in sdk.models.list()]
    assert "auto" in ids and "mock-a/mock-1" in ids


# --- fallback on provider errors ---------------------------------------------------------


def _failing(kind: str, status: int):
    async def complete(self, body, model):
        raise ProviderError(self.name, f"{kind} from {self.name}", kind=kind, status=status)

    return complete


async def test_provider_config_error_falls_back(gateway, auth, monkeypatch):
    from tomato.providers import registry

    monkeypatch.setattr(
        registry()["mock-a"],
        "complete",
        _failing("provider_config", 404).__get__(registry()["mock-a"]),
    )
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "mock-a/mock-1",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-b"


async def test_all_bad_request_is_400_not_503(gateway, auth, monkeypatch):
    from tomato.providers import registry

    for name in ("mock-a", "mock-b"):
        p = registry()[name]
        monkeypatch.setattr(p, "complete", _failing("bad_request", 400).__get__(p))
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


async def test_internal_usage_fields_not_exposed(gateway, auth, monkeypatch):
    from tomato.providers import registry

    p = registry()["mock-a"]
    original = p.complete

    async def with_cost(body, model):
        out = await original(body, model)
        out["usage"]["cost_usd"] = 0.5
        out["usage"]["estimated"] = True
        return out

    monkeypatch.setattr(p, "complete", with_cost)
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "mock-a/mock-1",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert set(r.json()["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
