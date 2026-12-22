"""M4: semantic cache — hits, isolation, the entity guard, what is never cached, TTL,
budgets on hits, PII safety, streaming, failures."""

import asyncio
import json

import pytest

from tests.conftest import ADMIN
from tomato.cache import embeddings
from tomato.cache.semantic import entities
from tomato.config import get_settings
from tomato.gateway import auth as auth_mod
from tomato.observability.drain import drain
from tomato.providers import registry
from tomato.providers.base import ProviderError
from tomato.resources import pg_pool


@pytest.fixture(autouse=True)
def cache_on(monkeypatch):
    monkeypatch.setattr(get_settings(), "cache_enabled", True)


def body(text="How do I get a refund for a late order?", model="mock-a/mock-1", **kw):
    return {"model": model, "messages": [{"role": "user", "content": text}], **kw}


def counter(monkeypatch, name="mock-a"):
    p = registry()[name]
    calls = {"n": 0}
    orig_c, orig_s = p.complete, p.stream

    async def complete(b, m):
        calls["n"] += 1
        return await orig_c(b, m)

    async def stream(b, m):
        calls["n"] += 1
        async for c in orig_s(b, m):
            yield c

    monkeypatch.setattr(p, "complete", complete)
    monkeypatch.setattr(p, "stream", stream)
    return calls


async def team(gateway, **kw):
    created = (await gateway.post("/api/eval/team", json=kw)).json()
    return created["team_id"], {"Authorization": f"Bearer {created['api_key']}"}


async def post(gateway, h, b, **headers):
    return await gateway.post("/v1/chat/completions", headers={**h, **headers}, json=b)


async def set_team(control, team_id, **fields):
    r = await control.patch(f"/api/control/teams/{team_id}", headers=ADMIN, json=fields)
    assert r.status_code == 200, r.text
    auth_mod.clear_local_cache()


# --- hits ------------------------------------------------------------------------------


async def test_exact_hit_skips_provider(gateway, monkeypatch):
    _, h = await team(gateway)
    calls = counter(monkeypatch)
    r1 = await post(gateway, h, body())
    r2 = await post(gateway, h, body("  how do I get a refund for a late order  "))  # case/space
    assert calls["n"] == 1
    assert r1.headers["x-tomato-cache"] == "miss_empty_scope"
    assert r2.headers["x-tomato-cache"] == "hit_exact"
    assert r2.headers["x-tomato-provider"] == "cache"
    c1, c2 = (r.json()["choices"][0]["message"]["content"] for r in (r1, r2))
    assert c1 == c2 and r2.json()["model"] == r1.json()["model"]
    assert r2.json()["usage"] == r1.json()["usage"]  # charged like the original (fraction 1.0)


async def test_semantic_hit_for_rephrasing(gateway, monkeypatch):
    _, h = await team(gateway)
    calls = counter(monkeypatch)
    await post(gateway, h, body("How do I get a refund for a late order?"))
    r = await post(gateway, h, body("how can I get refunds for late orders"))
    assert r.headers["x-tomato-cache"] == "hit_semantic" and calls["n"] == 1
    assert float(r.headers["x-tomato-cache-similarity"]) >= 0.95


async def test_entity_guard_blocks_similar_but_different(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    await set_team(control, team_id, cache_threshold=0.3)  # let similarity pass, test guard
    calls = counter(monkeypatch)
    await post(gateway, h, body("Please refund order 4521"))
    for text in [
        "Please refund order 4522",
        "Please do not refund order 4521",
        "Please refund order 4521 from Domino's",
    ]:
        r = await post(gateway, h, body(text))
        assert r.headers["x-tomato-cache"] == "miss_entity_guard", text
    assert calls["n"] == 4


def test_entity_fingerprint():
    assert entities("Refund order 4521") != entities("Refund order 4522")
    assert entities("I want a refund") != entities("I don't want a refund")
    assert entities("Order from Domino's") != entities("Order from Pizza Hut")
    assert entities("Is ORD-77AB shipped?") == entities("is ORD-77AB shipped")
    assert entities("call [PHONE_1]") == "[PHONE_1]"
    assert entities("How do I get a refund?") == entities("how can i get my refund")


# --- isolation and scope ---------------------------------------------------------------


async def test_teams_are_isolated(gateway, monkeypatch):
    _, a = await team(gateway)
    _, b = await team(gateway)
    calls = counter(monkeypatch)
    await post(gateway, a, body())
    r = await post(gateway, b, body())
    assert r.headers["x-tomato-cache"] == "miss_empty_scope" and calls["n"] == 2


@pytest.mark.parametrize(
    "variant",
    [
        {"model": "mock-b/mock-1"},
        {
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "How do I get a refund for a late order?"},
            ]
        },
        {"max_tokens": 50},
        {"response_format": {"type": "json_object"}},
    ],
)
async def test_scope_must_match_exactly(gateway, variant):
    _, h = await team(gateway)
    await post(gateway, h, body())
    r = await post(gateway, h, {**body(), **variant})
    assert r.headers["x-tomato-cache"].startswith("miss"), variant


async def test_different_history_is_a_different_scope(gateway):
    _, h = await team(gateway)
    q = {"role": "user", "content": "And when will it arrive?"}
    h1 = [
        {"role": "user", "content": "Where is order 1?"},
        {"role": "assistant", "content": "On the way."},
        q,
    ]
    h2 = [
        {"role": "user", "content": "Where is order 2?"},
        {"role": "assistant", "content": "On the way."},
        q,
    ]
    await post(gateway, h, {"model": "auto", "messages": h1})
    r = await post(gateway, h, {"model": "auto", "messages": h2})
    assert r.headers["x-tomato-cache"] == "miss_empty_scope"


# --- what is never cached ----------------------------------------------------------------


async def test_tool_calls_are_not_cached(gateway):
    _, h = await team(gateway)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        }
    ]
    for _ in range(2):
        r = await post(gateway, h, body("where is order 9", tools=tools))
        assert r.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert r.headers["x-tomato-cache"] == "miss_empty_scope"


async def test_hot_sampling_skips_cache(gateway):
    _, h = await team(gateway)
    await post(gateway, h, body(temperature=1.0))
    r = await post(gateway, h, body(temperature=1.0))
    assert r.headers["x-tomato-cache"] == "high_temperature"


async def test_truncated_and_failed_answers_are_not_cached(gateway, monkeypatch):
    _, h = await team(gateway)
    p = registry()["mock-a"]
    orig = p.complete

    async def truncated(b, m):
        out = await orig(b, m)
        out["choices"][0]["finish_reason"] = "length"
        return out

    monkeypatch.setattr(p, "complete", truncated)
    await post(gateway, h, body())
    monkeypatch.setattr(p, "complete", orig)
    r = await post(gateway, h, body())
    assert r.headers["x-tomato-cache"] == "miss_empty_scope"


async def test_skip_and_refresh_headers(gateway, monkeypatch):
    _, h = await team(gateway)
    calls = counter(monkeypatch)
    r = await post(gateway, h, body(), **{"X-Tomato-Cache": "skip"})
    assert r.headers["x-tomato-cache"] == "skip_header"
    r = await post(gateway, h, body())
    assert r.headers["x-tomato-cache"] == "miss_empty_scope"  # skip stored nothing
    r = await post(gateway, h, body(), **{"X-Tomato-Cache": "refresh"})
    assert r.headers["x-tomato-cache"] == "refresh_header"
    assert calls["n"] == 3
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "hit_exact"


async def test_team_can_disable_cache(gateway, control):
    team_id, h = await team(gateway)
    await set_team(control, team_id, cache_enabled=False)
    await post(gateway, h, body())
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "disabled"


# --- TTL, purge, failures ----------------------------------------------------------------


async def test_ttl_expiry(gateway, control):
    team_id, h = await team(gateway)
    await set_team(control, team_id, cache_ttl_seconds=1)
    await post(gateway, h, body())
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "hit_exact"
    await asyncio.sleep(1.2)
    r = await post(gateway, h, body("how can I get refunds for late orders"))
    assert r.headers["x-tomato-cache"] in ("miss_empty_scope", "miss_below_threshold")


async def test_purge(gateway, control):
    team_id, h = await team(gateway)
    await post(gateway, h, body())
    r = await control.delete(f"/api/control/cache?team_id={team_id}", headers=ADMIN)
    assert r.json()["deleted"] == 1
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "miss_empty_scope"


async def test_embedding_outage_is_a_miss_not_an_error(gateway, monkeypatch):
    _, h = await team(gateway)
    await post(gateway, h, body())

    async def down(text):
        raise embeddings.EmbeddingError("HTTP 503")

    monkeypatch.setattr("tomato.cache.semantic.embed", down)
    r = await post(gateway, h, body("something else entirely"))
    assert r.status_code == 200 and r.headers["x-tomato-cache"].startswith("embed_error")


# --- money, PII, streaming, metrics ------------------------------------------------------


async def test_hits_count_against_budget_and_match_ledger(gateway, control):
    team_id, h = await team(gateway, budget_inr=0.0001)
    codes = []
    for _ in range(40):  # the same prompt every time: hits must still exhaust the budget
        r = await post(gateway, h, body())
        codes.append(r.status_code)
        if r.status_code == 429:
            break
    assert codes[-1] == 429 and codes.count(200) >= 2
    await drain(max_seconds=5)
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        "select coalesce(sum(cost_inr),0) c, coalesce(sum(total_tokens),0) t,"
        " count(*) filter (where cache_hit) hits from traces where team_id=$1::uuid",
        team_id,
    )
    usage = (await control.get(f"/api/control/teams/{team_id}/usage", headers=ADMIN)).json()
    assert row["hits"] >= 1
    assert usage["tokens"] == row["t"]
    assert usage["spent_inr"] == pytest.approx(float(row["c"]), abs=len(codes) * 1e-6)


async def test_free_hits_when_charge_fraction_is_zero(gateway, monkeypatch):
    monkeypatch.setattr(get_settings(), "cache_hit_charge_fraction", 0.0)
    _, h = await team(gateway)
    await post(gateway, h, body())
    r = await post(gateway, h, body())
    assert r.headers["x-tomato-cache"] == "hit_exact"
    assert r.json()["usage"]["total_tokens"] == 0


async def test_cache_holds_no_pii_and_hits_restore_the_new_values(gateway):
    team_id, h = await team(gateway)
    await post(gateway, h, body("My number is 9876543210, where is my refund?"))
    r = await post(gateway, h, body("My number is 9123456780, where is my refund?"))
    assert r.headers["x-tomato-cache"] == "hit_exact"  # both redact to the same prompt
    reply = r.json()["choices"][0]["message"]["content"]
    assert "9123456780" in reply and "9876543210" not in reply
    row = await (await pg_pool.get()).fetchrow(
        "select prompt_text, response::text r from semantic_cache where team_id=$1::uuid", team_id
    )
    assert "9876543210" not in row["prompt_text"] + row["r"] and "[PHONE_1]" in row["prompt_text"]


async def test_stream_miss_is_stored_and_stream_hit_is_served(gateway, monkeypatch):
    _, h = await team(gateway)
    calls = counter(monkeypatch)
    await post(gateway, h, body(stream=True))
    r = await post(gateway, h, body(stream=True, stream_options={"include_usage": True}))
    assert r.headers["x-tomato-cache"] == "hit_exact" and calls["n"] == 1
    lines = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    text = "".join(
        json.loads(x)["choices"][0]["delta"].get("content") or ""
        for x in lines[:-1]
        if json.loads(x)["choices"]
    )
    assert "refund" in text.lower()


async def test_hit_rate_metric(gateway, control):
    team_id, h = await team(gateway)
    for _ in range(4):
        await post(gateway, h, body())
    m = (await control.get(f"/api/control/metrics?team_id={team_id}", headers=ADMIN)).json()
    assert m["summary"]["cache_hit_rate"] == pytest.approx(0.75)
    assert m["summary"]["cache_hits"] == 3 and m["summary"]["saved_inr"] > 0
    assert m["by_team"][0]["cache_hit_rate"] == pytest.approx(0.75)
    stats = (await control.get("/api/control/cache", headers=ADMIN)).json()["data"]
    assert any(s["team_id"] == team_id and s["hits"] == 3 for s in stats)


async def test_sweep_endpoint(worker):
    from tests.conftest import WORKER

    r = await worker.post("/internal/cache/sweep", headers=WORKER)
    assert r.status_code == 200 and "deleted" in r.json()


async def test_provider_failure_never_poisons_cache(gateway, monkeypatch):
    _, h = await team(gateway)
    originals = {n: registry()[n].complete for n in ("mock-a", "mock-b")}
    for name in originals:

        async def fail(b, m, name=name):
            raise ProviderError(name, "boom", kind="server_error", status=500)

        monkeypatch.setattr(registry()[name], "complete", fail)
    assert (await post(gateway, h, body())).status_code == 503
    for name, fn in originals.items():
        monkeypatch.setattr(registry()[name], "complete", fn)
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "miss_empty_scope"


async def test_chaos_requests_bypass_the_cache(gateway):
    _, h = await team(gateway)
    await post(gateway, h, body())
    r = await post(gateway, h, body(), **{"X-Tomato-Chaos": "fail-provider=mock-a"})
    assert r.headers["x-tomato-cache"] == "chaos_test"
    assert r.headers["x-tomato-provider"] == "mock-b"  # fallback really exercised


async def test_exact_layer_works_even_if_embeddings_are_down(gateway, monkeypatch):
    async def down(text):
        raise embeddings.EmbeddingError("HTTP 503")

    monkeypatch.setattr("tomato.cache.semantic.embed", down)
    _, h = await team(gateway)
    await post(gateway, h, body())
    assert (await post(gateway, h, body())).headers["x-tomato-cache"] == "hit_exact"
