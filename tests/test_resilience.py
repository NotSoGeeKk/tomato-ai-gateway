"""M2: retries, backoff, timeouts, circuit breaker, chaos, routes and policies."""

import asyncio
import json
import time
import uuid

from tests.conftest import ADMIN
from tomato.config import get_settings
from tomato.gateway import breaker
from tomato.gateway.resilience import backoff_delay
from tomato.providers import registry
from tomato.providers.base import ProviderError
from tomato.resources import pg_pool

MSG = [{"role": "user", "content": "hi"}]


def body(model="auto", **kw):
    return {"model": model, "messages": MSG, **kw}


def script(monkeypatch, name: str, outcomes: list, *, stream: bool = False) -> dict:
    """Make provider `name` follow a script per call: an exception to raise, a number of
    seconds to stall first, or "ok". The last outcome repeats. Returns a call counter."""
    p = registry()[name]
    calls = {"n": 0}
    if not stream:
        original = p.complete

        async def complete(body, model):
            o = outcomes[min(calls["n"], len(outcomes) - 1)]
            calls["n"] += 1
            if isinstance(o, Exception):
                raise o
            if isinstance(o, int | float):
                await asyncio.sleep(o)
            return await original(body, model)

        monkeypatch.setattr(p, "complete", complete)
    else:
        original_stream = p.stream

        async def gen(body, model):
            o = outcomes[min(calls["n"], len(outcomes) - 1)]
            calls["n"] += 1
            if isinstance(o, Exception):
                raise o
            if isinstance(o, int | float):
                await asyncio.sleep(o)
            async for c in original_stream(body, model):
                yield c

        monkeypatch.setattr(p, "stream", gen)
    return calls


def err(kind: str, status: int | None = None, retry_after: float | None = None):
    return ProviderError("mock", f"{kind}!", kind=kind, status=status, retry_after=retry_after)


async def post(gateway, auth, b, **headers):
    return await gateway.post("/v1/chat/completions", headers={**auth, **headers}, json=b)


async def trace_of(r) -> dict:
    from tomato.observability.drain import drain

    await drain(max_seconds=5)
    pool = await pg_pool.get()
    row = await pool.fetchrow("select * from traces where request_id=$1", r.headers["x-request-id"])
    out = dict(row)
    out["attempts"] = json.loads(out["attempts"])
    out["metadata"] = json.loads(out["metadata"])
    return out


# --- retries and backoff ---------------------------------------------------------------


async def test_5xx_is_retried_on_same_provider(gateway, auth, monkeypatch):
    calls = script(monkeypatch, "mock-a", [err("server_error", 503), "ok"])
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-a"
    assert calls["n"] == 2
    t = await trace_of(r)
    assert [a["error"] for a in t["attempts"]] == ["server_error"]


async def test_429_moves_on_without_retry(gateway, auth, monkeypatch):
    calls = script(monkeypatch, "mock-a", [err("rate_limited", 429, retry_after=0.001)])
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.headers["x-tomato-provider"] == "mock-b" and calls["n"] == 1


async def test_429_on_last_candidate_honors_short_retry_after(gateway, auth, monkeypatch, control):
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={"name": "only-a", "policy": "ordered", "models": ["mock-a/mock-1"]},
    )
    calls = script(monkeypatch, "mock-a", [err("rate_limited", 429, retry_after=0.001), "ok"])
    r = await post(gateway, auth, body("only-a"))
    assert r.status_code == 200 and calls["n"] == 2


async def test_long_retry_after_is_not_waited_for(gateway, auth, monkeypatch, control):
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={"name": "only-a", "policy": "ordered", "models": ["mock-a/mock-1"]},
    )
    calls = script(monkeypatch, "mock-a", [err("rate_limited", 429, retry_after=60), "ok"])
    started = time.perf_counter()
    r = await post(gateway, auth, body("only-a"))
    assert r.status_code == 503 and calls["n"] == 1 and time.perf_counter() - started < 1


def test_backoff_bounds(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "retry_backoff_base_ms", 100)
    monkeypatch.setattr(s, "retry_backoff_max_ms", 1000)
    for n in range(6):
        d = backoff_delay(n, None)
        assert 0.05 <= d <= 1.0
    assert backoff_delay(0, 0.5) >= 0.5  # Retry-After respected when within the cap
    assert backoff_delay(0, 5.0) is None  # longer than we hold a request: move on


async def test_bad_request_falls_back_but_never_trips_breaker(gateway, auth, monkeypatch):
    script(monkeypatch, "mock-a", [err("bad_request", 400)])
    for _ in range(6):
        r = await post(gateway, auth, body("mock-a/mock-1"))
        assert r.headers["x-tomato-provider"] == "mock-b"
    assert (await breaker.snapshot()).get("mock-a", {"state": "closed"})["state"] == "closed"


# --- timeouts --------------------------------------------------------------------------


async def test_non_stream_timeout_falls_back(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "attempt_timeout_s", 0.1)
    script(monkeypatch, "mock-a", [5.0])
    started = time.perf_counter()
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-b"
    assert time.perf_counter() - started < 1.5
    t = await trace_of(r)
    assert {a["error"] for a in t["attempts"]} == {"timeout"}


async def test_stream_first_token_timeout_falls_back(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "first_token_timeout_s", 0.1)
    script(monkeypatch, "mock-a", [5.0], stream=True)
    r = await post(gateway, auth, body("mock-a/mock-1", stream=True))
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-b"
    assert r.text.rstrip().endswith("[DONE]")


async def test_stream_idle_timeout_ends_with_error_event(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "stream_idle_timeout_s", 0.1)
    p = registry()["mock-a"]
    original = p.stream

    async def stalls(body, model):
        gen = original(body, model)
        yield await anext(gen)
        await asyncio.sleep(5)

    monkeypatch.setattr(p, "stream", stalls)
    r = await post(gateway, auth, body("mock-a/mock-1", stream=True))
    assert "stream stalled" in r.text and r.text.rstrip().endswith("[DONE]")
    assert (await trace_of(r))["status"] == "stream_error"


async def test_request_deadline_stops_new_attempts(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "request_deadline_s", 0.15)
    script(monkeypatch, "mock-a", [5.0])
    script(monkeypatch, "mock-b", [5.0])
    started = time.perf_counter()
    r = await post(gateway, auth, body())
    assert r.status_code == 503 and time.perf_counter() - started < 1.0
    t = await trace_of(r)
    assert any(a["error"] == "deadline" for a in t["attempts"])


# --- circuit breaker -------------------------------------------------------------------


async def test_breaker_opens_then_skips_provider_without_calling_it(gateway, auth, monkeypatch):
    calls = script(monkeypatch, "mock-a", [err("server_error", 503)])
    for _ in range(3):  # 2 tries each -> 6 consecutive failures >= 5
        r = await post(gateway, auth, body("mock-a/mock-1"))
        assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-b"
    assert (await breaker.snapshot())["mock-a"]["state"] == "open"
    before = calls["n"]
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert calls["n"] == before  # not even attempted
    t = await trace_of(r)
    assert t["attempts"][0]["error"] == "circuit_open"


async def test_breaker_half_open_probes_then_closes(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "cb_cooldown_s", 0.2)
    # 2 + 2 + 1 calls: the 5th consecutive failure opens the breaker, which also stops
    # the retry within that request. The provider is healthy afterwards.
    calls = script(monkeypatch, "mock-a", [err("server_error", 503)] * 5 + ["ok"])
    for _ in range(3):
        await post(gateway, auth, body("mock-a/mock-1"))
    assert calls["n"] == 5
    assert (await breaker.snapshot())["mock-a"]["state"] == "open"
    await asyncio.sleep(0.25)
    for _ in range(2):  # CB_PROBES_TO_CLOSE successful probes
        r = await post(gateway, auth, body("mock-a/mock-1"))
        assert r.headers["x-tomato-provider"] == "mock-a"
    assert (await breaker.snapshot())["mock-a"]["state"] == "closed"


async def test_failed_probe_reopens_with_doubled_cooldown():
    s = get_settings()
    for _ in range(5):
        await breaker.record("p", False)
    await breaker.refresh(force=True)
    st = breaker._snap.states["p"]
    assert st.state == "open" and st.cooldown == s.cb_cooldown_s
    # force cooldown expiry
    redis_state = f"open|{time.time() - 1}|{s.cb_cooldown_s}|0|0|0|0"
    from tomato.resources import redis_client

    await (await redis_client.get()).hset(breaker.STATES_KEY, "p", redis_state)
    await breaker.refresh(force=True)
    a = await breaker.admit("p")
    assert a.allowed and a.probe and a.state == "half_open"
    assert await breaker.record("p", False, probe=True) == "open"
    await breaker.refresh(force=True)
    assert breaker._snap.states["p"].cooldown == 2 * s.cb_cooldown_s


async def test_half_open_limits_concurrent_probes_and_lease_expires(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "cb_probe_lease_s", 0.2)
    from tomato.resources import redis_client

    await (await redis_client.get()).hset(
        breaker.STATES_KEY, "p", f"open|{time.time() - 1}|30|0|0|0|0"
    )
    await breaker.refresh(force=True)
    got = [await breaker.admit("p") for _ in range(s.cb_half_open_probes + 1)]
    assert [g.allowed for g in got] == [True] * s.cb_half_open_probes + [False]
    await asyncio.sleep(0.25)  # probes never reported: their slots expire
    assert (await breaker.admit("p")).allowed


async def test_failure_rate_opens_without_consecutive_failures():
    s = get_settings()
    state = None
    for i in range(s.cb_min_requests):
        state = await breaker.record("p", i % 2 == 0)  # alternate: never 2 failures in a row
    assert state == "open"


async def test_breaker_fails_open_when_redis_is_down(monkeypatch):
    from tomato.gateway import breaker as b

    async def down():
        raise ConnectionError("redis down")

    monkeypatch.setattr(b.redis_client, "get", down)
    b._snap.fetched_at = float("-inf")
    assert (await b.admit("x")).allowed
    assert await b.record("x", False) is None


async def test_chaos_feeds_breaker(gateway, auth):
    for _ in range(get_settings().cb_consecutive_failures):
        r = await post(gateway, auth, body(), **{"X-Tomato-Chaos": "fail-provider=mock-a"})
        assert r.status_code == 200
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert (await trace_of(r))["attempts"][0]["error"] == "circuit_open"


async def test_chaos_can_be_excluded_from_breaker(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "chaos_feeds_breaker", False)
    for _ in range(6):
        await post(gateway, auth, body(), **{"X-Tomato-Chaos": "fail-provider=mock-a"})
    r = await post(gateway, auth, body("mock-a/mock-1"))
    assert r.headers["x-tomato-provider"] == "mock-a"


async def test_all_breakers_open_still_serves_as_last_resort(gateway, auth):
    for p in ("mock-a", "mock-b"):
        for _ in range(5):
            await breaker.record(p, False)
    r = await post(gateway, auth, body())
    assert r.status_code == 200
    t = await trace_of(r)
    assert t["metadata"].get("breaker_bypassed") is True


async def test_chaos_still_succeeds_when_other_breaker_is_open(gateway, auth):
    for _ in range(5):
        await breaker.record("mock-b", False)
    r = await post(gateway, auth, body(), **{"X-Tomato-Chaos": "fail-provider=mock-a"})
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-b"


# --- policies and routes ---------------------------------------------------------------


async def test_policy_aliases(gateway, auth):
    for alias, policy in [("fastest", "fastest"), ("best", "quality"), ("cheapest", "cheapest")]:
        r = await post(gateway, auth, body(alias))
        assert r.status_code == 200 and r.headers["x-tomato-policy"] == policy
    r = await post(gateway, auth, body("auto"))
    assert r.headers["x-tomato-policy"] == "cheapest"  # team default
    r = await post(gateway, auth, body("gpt-4o"))  # unknown name -> team policy
    assert r.status_code == 200 and r.headers["x-tomato-policy"] == "cheapest"


async def test_fastest_follows_live_latency(gateway, auth):
    await breaker.record("mock-a", True, model_id="mock-a/mock-1", latency_ms=900)
    await breaker.record("mock-b", True, model_id="mock-b/mock-1", latency_ms=50)
    r = await post(gateway, auth, body("fastest"))
    assert r.headers["x-tomato-provider"] == "mock-b"
    for _ in range(20):  # mock-b gets slow; EWMA moves past mock-a
        await breaker.record("mock-b", True, model_id="mock-b/mock-1", latency_ms=5000)
    r = await post(gateway, auth, body("fastest"))
    assert r.headers["x-tomato-provider"] == "mock-a"


async def test_route_by_model_name_and_header(gateway, auth, control):
    r = await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={
            "name": "support-chat",
            "policy": "ordered",
            "models": ["mock-b/mock-1", "mock-a/mock-1"],
        },
    )
    assert r.status_code == 200, r.text
    r = await post(gateway, auth, body("support-chat"))
    assert r.headers["x-tomato-provider"] == "mock-b" and r.headers["x-tomato-policy"] == "ordered"
    assert (await trace_of(r))["metadata"]["route"] == "support-chat"
    r = await post(gateway, auth, body("anything"), **{"X-Tomato-Route": "support-chat"})
    assert r.headers["x-tomato-provider"] == "mock-b"
    r = await post(gateway, auth, body(), **{"X-Tomato-Route": "nope"})
    assert r.status_code == 400


async def test_ordered_route_chain_and_fallback(gateway, auth, control, monkeypatch):
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={
            "name": "b-then-a",
            "policy": "ordered",
            "models": ["mock-b/mock-1", "mock-a/mock-1"],
        },
    )
    script(monkeypatch, "mock-b", [err("server_error", 500)])
    r = await post(gateway, auth, body("b-then-a"))
    assert r.headers["x-tomato-provider"] == "mock-a"


async def test_team_route_overrides_global(gateway, control):
    created = (await gateway.post("/api/eval/team", json={})).json()
    key = {"Authorization": f"Bearer {created['api_key']}"}
    name = f"r-{uuid.uuid4().hex[:6]}"
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={"name": name, "policy": "ordered", "models": ["mock-a/mock-1"]},
    )
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={
            "name": name,
            "policy": "ordered",
            "models": ["mock-b/mock-1"],
            "team_id": created["team_id"],
        },
    )
    r = await post(gateway, key, body(name))
    assert r.headers["x-tomato-provider"] == "mock-b"


async def test_route_validation(control):
    r = await control.put(
        "/api/control/routes", headers=ADMIN, json={"name": "x", "policy": "ordered", "models": []}
    )
    assert r.status_code == 400
    r = await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={"name": "x", "policy": "cheapest", "models": ["nope/model"]},
    )
    assert r.status_code == 400 and "nope/model" in r.json()["error"]["message"]
    r = await control.put(
        "/api/control/routes", headers=ADMIN, json={"name": "Bad Name", "policy": "cheapest"}
    )
    assert r.status_code == 400


async def test_breaker_endpoints(control):
    for _ in range(5):
        await breaker.record("mock-a", False)
    data = (await control.get("/api/control/breakers", headers=ADMIN)).json()["data"]
    assert data["mock-a"]["state"] == "open" and data["mock-b"]["state"] == "closed"
    assert (await control.post("/api/control/breakers/reset", headers=ADMIN)).status_code == 200
    data = (await control.get("/api/control/breakers", headers=ADMIN)).json()["data"]
    assert data["mock-a"]["state"] == "closed"


async def test_pinned_only_mock_is_invisible_unless_named(gateway, auth, monkeypatch):
    from tomato.providers import available_models, provider_names

    monkeypatch.setattr(get_settings(), "mock_pinned_only", True)
    assert provider_names() == [] and available_models() == []  # no real keys in tests
    r = await post(gateway, auth, body("mock-a/mock-1"))  # named explicitly: served
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-a"
    r = await post(gateway, auth, body("auto"))  # never picked by routing
    assert r.status_code == 503
    assert (await gateway.get("/api/eval/providers")).json() == {"providers": []}


async def test_mock_pacing_override_is_per_request(gateway, auth):
    import time as _t

    started = _t.perf_counter()
    r = await post(
        gateway,
        auth,
        body("mock-a/mock-1", stream=True, mock={"ttft_ms": 120, "token_delay_ms": 0}),
    )
    assert r.status_code == 200 and _t.perf_counter() - started >= 0.12
