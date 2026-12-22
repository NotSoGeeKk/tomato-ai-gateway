import asyncio
import json
import time
import uuid

import pytest

from tests.conftest import ADMIN, WORKER
from tomato.config import get_settings
from tomato.observability import drain as drain_mod
from tomato.observability import trace as trace_mod
from tomato.observability.drain import GROUP, drain, ensure_group
from tomato.providers import registry
from tomato.providers.base import ProviderError
from tomato.resources import pg_pool, redis_client

HI = {"model": "auto", "messages": [{"role": "user", "content": "hello trace"}]}


async def traced(gateway, auth, body=HI, **headers):
    """Make a request with a unique session id, drain, return (response, trace rows)."""
    session = f"s-{uuid.uuid4().hex[:12]}"
    r = await gateway.post(
        "/v1/chat/completions", headers={**auth, "X-Tomato-Session": session, **headers}, json=body
    )
    await drain(max_seconds=5)
    pool = await pg_pool.get()
    rows = await pool.fetch("select * from traces where session_id = $1", session)
    return r, [dict(x) for x in rows]


# --- one trace per request, with the right fields -------------------------------------


async def test_non_stream_trace(gateway, auth):
    r, rows = await traced(gateway, auth)
    assert r.status_code == 200 and len(rows) == 1
    t = rows[0]
    assert t["request_id"] == r.headers["x-request-id"]
    assert (t["status"], t["http_status"], t["stream"]) == ("ok", 200, False)
    assert t["model"] == r.headers["x-tomato-model"] and t["provider"] in {"mock-a", "mock-b"}
    assert t["prompt_tokens"] > 0 and t["total_tokens"] > 0 and float(t["cost_inr"]) > 0
    assert t["latency_ms"] >= t["provider_ms"] >= 0
    assert t["overhead_ms"] == pytest.approx(t["latency_ms"] - t["provider_ms"], abs=0.05)
    assert t["routing_policy"] == "cheapest" and t["requested_model"] == "auto"
    assert t["fallback_count"] == 0 and t["cache_hit"] is False


async def test_stream_trace_has_usage_and_ttft(gateway, auth):
    r, rows = await traced(gateway, auth, {**HI, "stream": True})
    assert r.status_code == 200 and r.text.rstrip().endswith("data: [DONE]")
    t = rows[0]
    assert t["stream"] is True and t["status"] == "ok"
    assert t["completion_tokens"] > 0  # captured even though the client didn't ask for usage
    assert 0 < t["ttft_ms"] <= t["latency_ms"]


async def test_fallback_trace_records_attempts(gateway, auth):
    r, rows = await traced(
        gateway,
        auth,
        {**HI, "model": "mock-a/mock-1"},
        **{"X-Tomato-Chaos": "fail-provider=mock-a"},
    )
    t = rows[0]
    assert t["provider"] == "mock-b" and t["fallback_count"] == 1
    assert t["chaos"] == ["mock-a"]
    assert json.loads(t["attempts"])[0] == {"model": "mock-a/mock-1", "error": "chaos"}


async def test_failed_request_is_traced(gateway, auth):
    r, rows = await traced(gateway, auth, **{"X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    assert r.status_code == 503 and r.headers["x-request-id"]
    t = rows[0]
    assert (t["status"], t["http_status"], t["error_type"]) == (
        "error",
        503,
        "all_providers_failed",
    )
    assert t["model"] is None and t["fallback_count"] == 2


async def test_invalid_request_is_traced_as_4xx(gateway, auth):
    r, rows = await traced(gateway, auth, {"model": "auto", "messages": []})
    assert r.status_code == 400 and rows[0]["http_status"] == 400


async def test_mid_stream_failure_is_stream_error(gateway, auth, monkeypatch):
    p = registry()["mock-a"]
    original = p.stream

    async def broken(body, model):
        gen = original(body, model)
        yield await anext(gen)
        raise ProviderError("mock-a", "connection reset", kind="connection")

    monkeypatch.setattr(p, "stream", broken)
    r, rows = await traced(gateway, auth, {**HI, "model": "mock-a/mock-1", "stream": True})
    assert "upstream_stream_error" in r.text and r.text.rstrip().endswith("[DONE]")
    assert rows[0]["status"] == "stream_error"


async def test_server_timing_splits_gateway_and_provider(gateway, auth):
    r = await gateway.post("/v1/chat/completions", headers=auth, json=HI)
    st = r.headers["server-timing"]
    assert "gateway;dur=" in st and "provider;dur=" in st


# --- tracing never blocks or breaks a request -----------------------------------------


class _SlowRedis:
    async def xadd(self, *a, **k):
        await asyncio.sleep(5)


class _DownRedis:
    async def xadd(self, *a, **k):
        raise ConnectionError("redis down")


@pytest.mark.parametrize("fake", [_SlowRedis, _DownRedis])
async def test_trace_emit_failure_never_breaks_request(gateway, auth, monkeypatch, fake):
    # Auth is cached after the first call, so only the trace write sees the broken Redis.
    await gateway.post("/v1/chat/completions", headers=auth, json=HI)
    before = trace_mod.dropped_traces

    async def get():
        return fake()

    monkeypatch.setattr(trace_mod.redis_client, "get", get)
    started = time.perf_counter()
    r = await gateway.post("/v1/chat/completions", headers=auth, json=HI)
    elapsed = time.perf_counter() - started
    assert r.status_code == 200
    # ASGITransport waits for background tasks too; the emit is capped at 200 ms.
    assert elapsed < 1.0
    assert trace_mod.dropped_traces == before + 1


# --- drain semantics ------------------------------------------------------------------


def _record(**over):
    rec = {
        "request_id": f"req_{uuid.uuid4().hex}",
        "ts": time.time(),
        "endpoint": "chat.completions",
        "status": "ok",
        "http_status": 200,
        "latency_ms": 10.0,
    }
    rec.update(over)
    return rec


async def _xadd(raw: str):
    redis = await redis_client.get()
    return await redis.xadd(get_settings().trace_stream, {"t": raw})


async def test_drain_is_idempotent_and_skips_bad_entries():
    await drain(max_seconds=5)  # start from an empty queue
    rec = _record()
    await _xadd(json.dumps(rec))
    await _xadd(json.dumps(rec))  # redelivery / duplicate
    await _xadd("{not json")
    await _xadd(json.dumps({"request_id": "x"}))  # missing required fields
    stats = await drain(max_seconds=5)
    assert (stats["inserted"], stats["duplicates"], stats["bad"]) == (1, 1, 2)
    redis = await redis_client.get()
    assert await redis.xlen(get_settings().trace_stream) == 0  # acked and deleted
    pool = await pg_pool.get()
    assert (
        await pool.fetchval("select count(*) from traces where request_id=$1", rec["request_id"])
        == 1
    )


async def test_drain_reclaims_entries_from_a_crashed_drain(monkeypatch):
    await drain(max_seconds=5)
    await ensure_group()
    rec = _record()
    await _xadd(json.dumps(rec))
    redis = await redis_client.get()
    # A drain that read the entry and died before acking:
    got = await redis.xreadgroup(
        GROUP, "crashed-drain", {get_settings().trace_stream: ">"}, count=10
    )
    assert got and got[0][1]
    monkeypatch.setattr(drain_mod, "RECLAIM_IDLE_MS", 0)
    stats = await drain(max_seconds=5)
    assert stats["reclaimed"] == 1 and stats["inserted"] == 1


# --- worker + control plane endpoints ---------------------------------------------------


async def test_worker_endpoints_require_secret(worker):
    assert (await worker.post("/internal/traces/drain")).status_code == 401
    assert (
        await worker.post("/internal/traces/drain", headers={"Authorization": "Bearer nope"})
    ).status_code == 401
    r = await worker.post("/internal/traces/drain", headers=WORKER)
    assert r.status_code == 200 and "inserted" in r.json()
    r = await worker.get("/internal/traces/stats", headers=WORKER)
    assert set(r.json()) >= {"backlog", "pending"}


async def test_control_api_requires_admin(control):
    for path in ("/api/control/metrics", "/api/control/traces", "/api/control/teams"):
        r = await control.get(path)
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"


async def test_login_cookie_flow(control):
    r = await control.get("/admin")
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    r = await control.post(
        "/admin/login",
        content="token=wrong",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert r.headers["location"] == "/admin/login?error=1"
    r = await control.post(
        "/admin/login",
        content="token=test-admin-token",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 303 and "tomato_admin" in r.headers["set-cookie"]
    assert "test-admin-token" not in r.headers["set-cookie"]  # cookie holds an HMAC only
    control.cookies.set("tomato_admin", r.cookies["tomato_admin"])
    page = await control.get("/admin")
    assert page.status_code == 200 and "Gateway Dashboard" in page.text
    assert (await control.get("/api/control/metrics")).status_code == 200


async def _seed(team_id: str, n_ok: int = 100):
    pool = await pg_pool.get()
    now = time.time()
    recs = [
        _record(
            team_id=team_id,
            latency_ms=float(i),
            overhead_ms=1.0,
            provider_ms=float(i) - 1,
            cost_inr=0.01,
            total_tokens=10,
            provider="mock-a",
            model="mock-a/mock-1",
            ts=now - 30,
        )
        for i in range(1, n_ok + 1)
    ]
    recs += [
        _record(
            team_id=team_id,
            status="error",
            http_status=503,
            latency_ms=5.0,
            ts=now - 30,
            attempts=[
                {"model": "mock-a/mock-1", "error": "server_error"},
                {"model": "mock-b/mock-1", "error": "chaos"},
            ],
        ),
        _record(team_id=team_id, status="error", http_status=429, latency_ms=1.0, ts=now - 30),
    ]
    await pool.fetch(drain_mod.INSERT_SQL, json.dumps(recs))


async def test_metrics_numbers(control, gateway):
    team = (await gateway.post("/api/eval/team", json={})).json()["team_id"]
    await _seed(team)
    r = await control.get(f"/api/control/metrics?window=1h&team_id={team}", headers=ADMIN)
    assert r.status_code == 200
    m = r.json()
    s = m["summary"]
    assert s["requests"] == 102 and s["errors"] == 1 and s["rejected"] == 1
    assert s["error_rate"] == pytest.approx(1 / 102, abs=1e-4)
    assert s["p50_ms"] == pytest.approx(50.5, abs=0.1)
    assert s["p95_ms"] == pytest.approx(95.05, abs=0.1)  # 429/503 excluded from latency
    assert s["overhead_p95_ms"] == pytest.approx(1.0)
    assert s["spend_inr"] == pytest.approx(1.0)
    assert s["tokens"] == 1000
    [row] = m["by_team"]
    assert (
        row["team_id"] == team and row["requests"] == 102 and row["spend_inr"] == pytest.approx(1.0)
    )
    prov = {p["provider"]: p for p in m["by_provider"]}
    assert prov["mock-a"]["served"] == 100 and prov["mock-a"]["failed"] == 1
    assert prov["mock-a"]["error_rate"] == pytest.approx(1 / 101, abs=1e-4)
    assert prov["mock-b"]["chaos_skips"] == 1 and prov["mock-b"]["failed"] == 0
    assert sum(b["requests"] for b in m["series"]) == 102


async def test_trace_list_and_detail(control, gateway, auth):
    session = f"s-{uuid.uuid4().hex[:12]}"
    r = await gateway.post(
        "/v1/chat/completions", headers={**auth, "X-Tomato-Session": session}, json=HI
    )
    # metrics drains first, then the list is current
    await control.get("/api/control/metrics", headers=ADMIN)
    listed = (await control.get(f"/api/control/traces?session_id={session}", headers=ADMIN)).json()[
        "data"
    ]
    assert [t["request_id"] for t in listed] == [r.headers["x-request-id"]]
    detail = (
        await control.get(f"/api/control/traces/{listed[0]['request_id']}", headers=ADMIN)
    ).json()
    assert detail["session_id"] == session and isinstance(detail["attempts"], list)
    assert (await control.get("/api/control/traces/req_missing", headers=ADMIN)).status_code == 404


async def test_post_response_hooks_run_concurrently_and_are_timed():
    ctx = trace_mod.TraceContext(
        request_id=f"req_{uuid.uuid4().hex}",
        started=time.perf_counter(),
        ts=time.time(),
        endpoint="chat.completions",
    )
    done = {}

    async def slow():
        await asyncio.sleep(0.3)

    async def fast():
        done["fast_at"] = time.perf_counter()

    ctx.defer("slow_one", slow)
    ctx.defer("fast_one", fast)
    started = time.perf_counter()
    await trace_mod.emit(ctx)
    assert done["fast_at"] - started < 0.1  # not stuck behind the slow hook
    timings = ctx.metadata["post_response_ms"]
    assert set(timings) == {"slow_one", "fast_one"} and timings["slow_one"] >= 290
