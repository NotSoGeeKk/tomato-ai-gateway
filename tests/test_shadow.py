"""G3: shadow traffic: sample after the response, replay against a candidate, compare."""

import json

import pytest

from tests.conftest import ADMIN
from tomato.config import get_settings
from tomato.providers import registry
from tomato.providers.base import ProviderError
from tomato.resources import pg_pool, redis_client
from tomato.shadow import shadow

MSG = [{"role": "user", "content": "Where is my order 4521?"}]


@pytest.fixture(autouse=True)
async def clean_queue():
    shadow.clear_cache()
    redis = await redis_client.get()
    await redis.delete(get_settings().shadow_stream)
    yield
    shadow.clear_cache()


async def team(gateway):
    created = (await gateway.post("/api/eval/team", json={})).json()
    return created["team_id"], {"Authorization": f"Bearer {created['api_key']}"}


async def shadow_config(control, team_id, **kw):
    body = {
        "team_id": team_id,
        "candidate_model": "mock-b/mock-1",
        "sample_rate": 1.0,
        "judge_rate": 0.0,
        **kw,
    }
    r = await control.post("/api/control/shadow", headers=ADMIN, json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


async def queued() -> list[dict]:
    redis = await redis_client.get()
    entries = await redis.xrange(get_settings().shadow_stream)
    return [json.loads(f["j"]) for _, f in entries]


async def chat(gateway, h, **extra):
    body = {"model": "mock-a/mock-1", "messages": MSG, **extra.pop("body", {})}
    return await gateway.post("/v1/chat/completions", headers={**h, **extra}, json=body)


async def results(config_id):
    pool = await pg_pool.get()
    return [
        dict(r)
        for r in await pool.fetch(
            "select * from shadow_results where config_id = $1::uuid", config_id
        )
    ]


# --- end to end ----------------------------------------------------------------------------


async def test_sampled_request_is_replayed_and_compared(gateway, control):
    team_id, h = await team(gateway)
    cid = await shadow_config(control, team_id)
    r = await chat(gateway, h)
    assert r.status_code == 200 and r.headers["x-tomato-provider"] == "mock-a"
    jobs = await queued()
    assert len(jobs) == 1 and jobs[0]["primary"]["model"] == "mock-a/mock-1"
    stats = await shadow.tick(max_seconds=5)
    assert stats["processed"] == 1 and stats["backlog"] == 0
    [row] = await results(cid)
    assert (row["primary_model"], row["candidate_model"]) == ("mock-a/mock-1", "mock-b/mock-1")
    assert row["error"] is None and row["candidate_latency_ms"] is not None  # mock: ~0 ms
    assert float(row["candidate_cost_inr"]) > 0 and row["similarity"] > 0.5
    assert row["request_id"] == r.headers["x-request-id"]
    rep = (await control.get(f"/api/control/shadow/{cid}/report", headers=ADMIN)).json()
    assert rep["compared"] == 1 and rep["candidate_errors"] == 0
    assert rep["cost_inr"]["candidate_vs_primary"] is not None
    assert rep["latency_ms"]["candidate_p50"] is not None and rep["similarity"]["n"] == 1


async def test_streamed_requests_are_shadowed(gateway, control):
    team_id, h = await team(gateway)
    cid = await shadow_config(control, team_id)
    await chat(gateway, h, body={"stream": True})
    await shadow.tick(max_seconds=5)
    [row] = await results(cid)
    assert "Mock reply" in row["primary_output"] and row["candidate_output"]


async def test_candidate_sees_only_redacted_text(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    await shadow_config(control, team_id)
    seen = []
    p = registry()["mock-b"]
    orig = p.complete

    async def capture(body, model):
        seen.append(json.dumps(body))
        return await orig(body, model)

    monkeypatch.setattr(p, "complete", capture)
    await chat(gateway, h, body={"messages": [{"role": "user", "content": "Call 9876543210"}]})
    assert "9876543210" not in json.dumps(await queued())
    await shadow.tick(max_seconds=5)
    assert seen and "9876543210" not in seen[0] and "[PHONE_1]" in seen[0]


async def test_tool_call_agreement(gateway, control):
    team_id, h = await team(gateway)
    cid = await shadow_config(control, team_id)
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
    await chat(gateway, h, body={"tools": tools})
    await shadow.tick(max_seconds=5)
    [row] = await results(cid)
    assert row["tool_agree"] is True  # both picked get_order(order_id="4521")


async def test_candidate_failure_is_recorded_not_raised(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    cid = await shadow_config(control, team_id)

    async def down(body, model):
        raise ProviderError("mock-b", "boom", kind="server_error", status=500)

    monkeypatch.setattr(registry()["mock-b"], "complete", down)
    await chat(gateway, h)
    await shadow.tick(max_seconds=5)
    [row] = await results(cid)
    assert row["error"] and "boom" in row["error"]
    rep = (await control.get(f"/api/control/shadow/{cid}/report", headers=ADMIN)).json()
    assert rep["candidate_errors"] == 1 and rep["compared"] == 0


# --- what is never shadowed ----------------------------------------------------------------


async def test_exclusions(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    await shadow_config(control, team_id)
    await chat(gateway, h, **{"X-Tomato-Chaos": "fail-provider=mock-b"})  # chaos test
    await chat(gateway, h, **{"X-Tomato-Session": "eval:123"})  # eval run
    await chat(gateway, h, body={"model": "mock-b/mock-1"})  # served by the candidate
    assert await queued() == []
    monkeypatch.setattr(get_settings(), "cache_enabled", True)
    await chat(gateway, h)  # first: queued
    await chat(gateway, h)  # cache hit: not
    assert len(await queued()) == 1


async def test_sample_rate_daily_cap_and_pause(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    cid = await shadow_config(control, team_id, sample_rate=0.5, max_daily=2)
    monkeypatch.setattr(shadow.random, "random", lambda: 0.7)  # above the sample rate
    await chat(gateway, h)
    assert await queued() == []
    monkeypatch.setattr(shadow.random, "random", lambda: 0.1)
    for _ in range(4):
        await chat(gateway, h)
    assert len(await queued()) == 2  # daily cap
    await control.patch(f"/api/control/shadow/{cid}", headers=ADMIN, json={"enabled": False})
    shadow.clear_cache()  # what the 15 s cache expiry does in production
    await chat(gateway, h)
    assert len(await queued()) == 2


async def test_shadow_failure_never_affects_the_response(gateway, control, monkeypatch):
    team_id, h = await team(gateway)
    await shadow_config(control, team_id)

    async def broken(**kw):
        raise RuntimeError("shadow down")

    monkeypatch.setattr(shadow, "maybe_enqueue", broken)
    r = await chat(gateway, h)
    assert r.status_code == 200 and "Mock reply" in r.json()["choices"][0]["message"]["content"]


async def test_global_config_applies_to_every_team(gateway, control):
    _, h = await team(gateway)
    cid = await shadow_config(control, None)
    await chat(gateway, h)
    assert len(await queued()) == 1
    await control.patch(f"/api/control/shadow/{cid}", headers=ADMIN, json={"enabled": False})


# --- judge and helpers -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("roll", "said", "expected"),
    [
        (0.4, "A", "candidate"),
        (0.4, "B", "primary"),
        (0.6, "A", "primary"),
        (0.6, "B", "candidate"),
        (0.6, "tie", "tie"),
    ],
)
async def test_judge_maps_back_through_the_random_order(monkeypatch, roll, said, expected):
    p = registry()["mock-a"]
    orig = p.complete

    async def judge_reply(body, model):
        out = await orig(body, model)
        out["choices"][0]["message"]["content"] = json.dumps({"winner": said, "reason": "r"})
        return out

    monkeypatch.setattr(p, "complete", judge_reply)
    monkeypatch.setattr(shadow.random, "random", lambda: roll)  # < 0.5: candidate shown as A
    verdict, reason = await shadow.judge(
        {"messages": MSG}, "primary text", "candidate text", "mock-a/mock-1"
    )
    assert verdict == expected and reason == "r"


def test_tool_agreement_ignores_argument_formatting():
    a = [{"name": "get_order", "arguments": '{"order_id": "4521"}'}]
    b = [{"name": "get_order", "arguments": '{"order_id":"4521"}'}]
    c = [{"name": "get_order", "arguments": '{"order_id":"4522"}'}]
    assert shadow.tool_agreement(a, b) is True
    assert shadow.tool_agreement(a, c) is False
    assert shadow.tool_agreement([], []) is None


async def test_config_validation_and_pages(control):
    r = await control.post(
        "/api/control/shadow",
        headers=ADMIN,
        json={"candidate_model": "nope/model", "sample_rate": 0.1},
    )
    assert r.status_code == 400
    r = await control.post(
        "/api/control/shadow",
        headers=ADMIN,
        json={"candidate_model": "mock-b/mock-1", "sample_rate": 0},
    )
    assert r.status_code == 400
    assert (
        await control.get(
            "/api/control/shadow/00000000-0000-0000-0000-000000000000/report", headers=ADMIN
        )
    ).status_code == 404
    assert (await control.get("/admin/shadow")).status_code == 303
