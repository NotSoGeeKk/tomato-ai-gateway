"""M3: per-key rate limits, per-team ₹ and token budgets, usage accounting."""

import asyncio
import json
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from tests.conftest import ADMIN
from tomato.config import get_settings
from tomato.gateway import auth as auth_mod
from tomato.gateway import limits
from tomato.observability.drain import drain
from tomato.resources import pg_pool, redis_client

MSG = [{"role": "user", "content": "hello budget"}]
CHAT = {"model": "auto", "messages": MSG}


async def make_team(gateway, **kw) -> tuple[str, dict]:
    created = (await gateway.post("/api/eval/team", json=kw)).json()
    return created["team_id"], {"Authorization": f"Bearer {created['api_key']}"}


async def chat(gateway, headers, body=CHAT, **extra):
    return await gateway.post("/v1/chat/completions", headers={**headers, **extra}, json=body)


async def usage(control, team_id) -> dict:
    r = await control.get(f"/api/control/teams/{team_id}/usage", headers=ADMIN)
    assert r.status_code == 200, r.text
    return r.json()


async def ledger(team_id) -> tuple[float, int, int]:
    await drain(max_seconds=5)
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        "select coalesce(sum(cost_inr),0) c, coalesce(sum(total_tokens),0) t, count(*) n"
        " from traces where team_id=$1::uuid and http_status=200",
        team_id,
    )
    return float(row["c"]), int(row["t"]), int(row["n"])


# --- rate limits -----------------------------------------------------------------------


async def test_rpm_limit_exact_with_clear_429(gateway):
    _, h = await make_team(gateway, rpm=3)
    remaining = []
    for _ in range(3):
        r = await chat(gateway, h)
        assert r.status_code == 200
        remaining.append(r.headers["x-ratelimit-remaining-requests"])
    assert remaining == ["2", "1", "0"]
    r = await chat(gateway, h)
    assert r.status_code == 429
    e = r.json()["error"]
    assert (e["type"], e["code"]) == ("rate_limit_error", "rate_limit_exceeded")
    assert "3 requests per 60s" in e["message"]
    assert 1 <= int(r.headers["retry-after"]) <= 61
    assert r.headers["x-ratelimit-remaining-requests"] == "0"


async def test_rejected_requests_do_not_consume_slots_and_window_slides(gateway, monkeypatch):
    monkeypatch.setattr(get_settings(), "rate_limit_window_s", 0.5)
    _, h = await make_team(gateway, rpm=2)
    assert [(await chat(gateway, h)).status_code for _ in range(4)] == [200, 200, 429, 429]
    await asyncio.sleep(0.55)
    assert (await chat(gateway, h)).status_code == 200


async def test_rpm_is_per_key(gateway, control):
    team_id, h1 = await make_team(gateway, rpm=1)
    k2 = (
        await control.post(f"/api/control/teams/{team_id}/keys", headers=ADMIN, json={"rpm": 1})
    ).json()["api_key"]
    h2 = {"Authorization": f"Bearer {k2}"}
    assert (await chat(gateway, h1)).status_code == 200
    assert (await chat(gateway, h1)).status_code == 429
    assert (await chat(gateway, h2)).status_code == 200  # own window


async def test_rate_limited_request_is_traced(gateway):
    team_id, h = await make_team(gateway, rpm=1)
    await chat(gateway, h)
    r = await chat(gateway, h)
    await drain(max_seconds=5)
    pool = await pg_pool.get()
    row = await pool.fetchrow("select * from traces where request_id=$1", r.headers["x-request-id"])
    assert row["http_status"] == 429 and row["error_type"] == "rate_limit_exceeded"


async def test_limits_fail_open_when_redis_is_down(gateway, monkeypatch):
    _, h = await make_team(gateway, rpm=1, budget_inr=0.0000001)
    await chat(gateway, h)  # warm the auth cache

    async def down():
        raise ConnectionError("redis down")

    monkeypatch.setattr(limits.redis_client, "get", down)
    for _ in range(3):  # over both the RPM and the budget, yet served
        assert (await chat(gateway, h)).status_code == 200


# --- budgets ---------------------------------------------------------------------------


async def test_inr_budget_enforced_and_accounting_matches_ledger(gateway, control):
    team_id, h = await make_team(gateway, budget_inr=0.0001)
    codes = []
    for _ in range(40):
        r = await chat(gateway, h)
        codes.append(r.status_code)
        if r.status_code == 429:
            break
    assert codes[-1] == 429 and codes.count(200) >= 2
    e = r.json()["error"]
    assert (e["type"], e["code"]) == ("insufficient_quota", "budget_exceeded")
    assert "₹0.0001" in e["message"] and "Resets" in e["message"]
    assert int(r.headers["retry-after"]) > 0  # monthly budget: seconds until reset
    u = await usage(control, team_id)
    assert u["spent_inr"] >= 0.0001 and u["reserved_inr"] == 0 and u["in_flight"] == 0
    # Once spent >= budget nothing more is admitted.
    assert (await chat(gateway, h)).status_code == 429
    # Counters match the trace ledger (each value rounded to 1 micro-rupee).
    cost, tokens, n = await ledger(team_id)
    assert n == codes.count(200)
    assert u["spent_inr"] == pytest.approx(cost, abs=n * 1e-6)
    assert u["tokens"] == tokens


async def test_token_budget_via_control_plane(gateway, control):
    team_id, h = await make_team(gateway)
    r = await control.patch(
        f"/api/control/teams/{team_id}",
        headers=ADMIN,
        json={"token_budget": 60, "budget_period": "day"},
    )
    assert r.status_code == 200 and r.json()["token_budget"] == 60
    auth_mod.clear_local_cache()  # what AUTH_CACHE_TTL_S expiry does in production
    for _ in range(40):
        r = await chat(gateway, h)
        if r.status_code == 429:
            break
    assert r.json()["error"]["code"] == "token_budget_exceeded"
    assert "of 60 tokens today" in r.json()["error"]["message"]
    u = await usage(control, team_id)
    assert u["tokens"] >= 60 and u["period"] == "day"


async def test_concurrent_burst_cannot_overspend(gateway, control, monkeypatch):
    # Budget smaller than one request's reservation: exactly one of a burst gets in.
    monkeypatch.setattr(get_settings(), "mock_latency_ms", 200)
    team_id, h = await make_team(gateway, budget_inr=0.0005)
    codes = await asyncio.gather(*(chat(gateway, h) for _ in range(8)))
    assert sorted(r.status_code for r in codes) == [200] + [429] * 7
    held = [r for r in codes if r.status_code == 429][0].json()["error"]["message"]
    assert "held by in-flight requests" in held
    # After it settles at its (much smaller) real cost, budget remains: next one is admitted.
    assert (await chat(gateway, h)).status_code == 200
    assert (await usage(control, team_id))["in_flight"] == 0


async def test_failed_request_releases_reservation(gateway, control):
    team_id, h = await make_team(gateway, budget_inr=1.0)
    r = await chat(gateway, h, **{"X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    assert r.status_code == 503
    u = await usage(control, team_id)
    assert (u["spent_inr"], u["reserved_inr"], u["in_flight"]) == (0, 0, 0)


async def test_stale_reservation_expires(gateway, control, monkeypatch):
    team_id, _ = await make_team(gateway, budget_inr=0.0005)
    principal_row = await (await pg_pool.get()).fetchrow(
        "select k.key_hash from api_keys k where k.team_id=$1::uuid", team_id
    )
    principal = await auth_mod._load_from_db(principal_row["key_hash"])
    monkeypatch.setattr(get_settings(), "budget_reservation_ttl_s", 0.2)
    await limits.reserve(principal, "req_crashed", 0.001, 600)  # never settled
    with pytest.raises(Exception) as ei:
        await limits.reserve(principal, "req_next", 0.0001, 10)
    assert ei.value.status == 429
    await asyncio.sleep(0.25)
    await limits.reserve(principal, "req_after", 0.0001, 10)  # admitted again
    assert (await usage(control, team_id))["in_flight"] == 1


async def test_counters_rebuilt_from_ledger(gateway, control):
    team_id, h = await make_team(gateway, budget_inr=10.0)
    for _ in range(3):
        assert (await chat(gateway, h)).status_code == 200
    cost, tokens, _ = await ledger(team_id)
    redis = await redis_client.get()
    await redis.delete(*[k async for k in redis.scan_iter(match=f"tomato:bud:{{{team_id}}}:*")])
    u = await usage(control, team_id)  # Redis lost the counters; rebuilt from traces
    assert u["spent_inr"] == pytest.approx(cost, abs=3e-6) and u["tokens"] == tokens
    assert (await chat(gateway, h)).status_code == 200
    assert (await usage(control, team_id))["tokens"] > tokens


async def test_clearing_budget_with_null(gateway, control):
    team_id, h = await make_team(gateway, budget_inr=0.0000001)
    await chat(gateway, h)
    assert (await chat(gateway, h)).status_code == 429
    r = await control.patch(
        f"/api/control/teams/{team_id}", headers=ADMIN, json={"budget_inr": None}
    )
    assert r.json()["budget_inr"] is None
    auth_mod.clear_local_cache()
    assert (await chat(gateway, h)).status_code == 200


# --- usage accounting matches the provider ---------------------------------------------


async def test_trace_tokens_equal_provider_usage_non_stream(gateway):
    team_id, h = await make_team(gateway)
    r = await chat(gateway, h)
    await drain(max_seconds=5)
    row = await (await pg_pool.get()).fetchrow(
        "select * from traces where request_id=$1", r.headers["x-request-id"]
    )
    u = r.json()["usage"]
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (
        u["prompt_tokens"],
        u["completion_tokens"],
        u["total_tokens"],
    )
    assert row["usage_estimated"] is False


async def test_trace_tokens_equal_provider_usage_stream(gateway):
    _, h = await make_team(gateway)
    r = await chat(gateway, h, {**CHAT, "stream": True, "stream_options": {"include_usage": True}})
    usage_chunk = [
        json.loads(line[6:])
        for line in r.text.splitlines()
        if line.startswith("data: {") and '"usage"' in line
    ][-1]["usage"]
    await drain(max_seconds=5)
    row = await (await pg_pool.get()).fetchrow(
        "select * from traces where request_id=$1", r.headers["x-request-id"]
    )
    assert row["total_tokens"] == usage_chunk["total_tokens"]
    assert row["completion_tokens"] == usage_chunk["completion_tokens"]


# --- periods and control plane ---------------------------------------------------------


def test_budget_periods_in_ist():
    ist = ZoneInfo("Asia/Kolkata")
    # 23:30 UTC on Dec 31 is already Jan 1 in India.
    t = datetime(2026, 12, 31, 23, 30, tzinfo=ZoneInfo("UTC"))
    day = limits.current_period("day", t)
    assert day.id == "2027-01-01" and day.resets_at == datetime(2027, 1, 2, tzinfo=ist)
    month = limits.current_period("month", datetime(2026, 12, 15, tzinfo=ist))
    assert month.id == "2026-12" and month.resets_at == datetime(2027, 1, 1, tzinfo=ist)
    total = limits.current_period("total")
    assert total.id == "all" and total.resets_at is None and total.seconds_to_reset() is None


async def test_revoked_key_is_rejected(gateway, control):
    team_id, h = await make_team(gateway)
    assert (await chat(gateway, h)).status_code == 200
    key_id = (await control.get(f"/api/control/teams/{team_id}/keys", headers=ADMIN)).json()[
        "data"
    ][0]["id"]
    assert (
        await control.post(f"/api/control/keys/{key_id}/revoke", headers=ADMIN)
    ).status_code == 200
    auth_mod.clear_local_cache()
    assert (await chat(gateway, h)).status_code == 401


async def test_create_team_and_patch_key_rpm(gateway, control):
    r = await control.post(
        "/api/control/teams",
        headers=ADMIN,
        json={"name": f"support-{id(control)}", "rpm": 1, "budget_inr": 50},
    )
    assert r.status_code == 200
    body = r.json()
    h = {"Authorization": f"Bearer {body['api_key']}"}
    assert body["team"]["budget_inr"] == 50
    assert (await chat(gateway, h)).status_code == 200
    assert (await chat(gateway, h)).status_code == 429
    key_id = (
        await control.get(f"/api/control/teams/{body['team']['id']}/keys", headers=ADMIN)
    ).json()["data"][0]["id"]
    await control.patch(f"/api/control/keys/{key_id}", headers=ADMIN, json={"rpm": 100})
    auth_mod.clear_local_cache()
    assert (await chat(gateway, h)).status_code == 200


async def test_tiny_budget_keeps_its_precision(gateway, control):
    team_id, h = await make_team(gateway, budget_inr=0.00001)
    assert (await chat(gateway, h)).status_code == 200  # not rounded down to ₹0
    assert (await chat(gateway, h)).status_code == 429


async def test_team_list_with_usage_and_search(gateway, control):
    name = f"payments-{uuid.uuid4().hex[:6]}"
    r = await control.post(
        "/api/control/teams", headers=ADMIN, json={"name": name, "budget_inr": 10, "rpm": 100}
    )
    h = {"Authorization": f"Bearer {r.json()['api_key']}"}
    await chat(gateway, h)
    listed = (
        await control.get(f"/api/control/teams?with_usage=true&q={name}", headers=ADMIN)
    ).json()["data"]
    assert [t["name"] for t in listed] == [name]
    t = listed[0]
    assert t["active_keys"] == 1 and t["usage"]["spent_inr"] > 0 and t["budget_inr"] == 10


async def test_team_detail_has_keys_routes_and_usage(gateway, control):
    created = (
        await control.post(
            "/api/control/teams", headers=ADMIN, json={"name": f"ops-{uuid.uuid4().hex[:6]}"}
        )
    ).json()
    tid = created["team"]["id"]
    await control.put(
        "/api/control/routes",
        headers=ADMIN,
        json={"name": "ops-chat", "policy": "cheapest", "team_id": tid},
    )
    d = (await control.get(f"/api/control/teams/{tid}", headers=ADMIN)).json()
    assert d["name"] == created["team"]["name"] and len(d["keys"]) == 1
    assert [r["name"] for r in d["routes"]] == ["ops-chat"]
    assert d["usage"]["spent_inr"] == 0 and d["usage"]["period"] == "month"
    assert (
        await control.get(f"/api/control/teams/{uuid.uuid4()}", headers=ADMIN)
    ).status_code == 404


async def test_admin_pages_share_navigation(control):
    assert (await control.get("/admin/teams")).status_code == 303  # needs sign-in
    r = await control.post(
        "/admin/login",
        content="token=test-admin-token",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    control.cookies.set("tomato_admin", r.cookies["tomato_admin"])
    for path, title in (
        ("/admin", "Gateway Dashboard"),
        ("/admin/teams", "Teams and Keys"),
        ("/admin/prompts", "Prompts and Evals"),
    ):
        page = (await control.get(path)).text
        assert f"<title>{title}</title>" in page
        assert 'href="/admin/teams"' in page and 'aria-current="page"' in page
