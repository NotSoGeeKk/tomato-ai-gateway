"""M6: prompt registry (versions, variables, labels, promotion) and evals (runs comparing
prompt versions across models on accuracy, latency and cost)."""

import asyncio
import json
import uuid

import httpx
import pytest

from tests.conftest import ADMIN, WORKER
from tomato.errors import APIError
from tomato.evals import runner, scorers
from tomato.gateway.app import app as gateway_app
from tomato.observability.drain import drain
from tomato.prompts import registry
from tomato.providers import registry as providers
from tomato.providers.base import ProviderError
from tomato.resources import pg_pool

V1 = [{"role": "user", "content": "{{question}}"}]
V2 = [
    {"role": "system", "content": "You are Tomato support. Always cite the order id."},
    {"role": "user", "content": "{{question}} (order {{order_id}})"},
]


@pytest.fixture(autouse=True)
def fast_labels(monkeypatch):
    registry.clear_caches()
    monkeypatch.setattr(registry, "PROMPT_LABEL_CACHE_S", 0.2)
    runner.client_factory = lambda: httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway_app), base_url="http://gw", timeout=30
    )
    yield
    runner.client_factory = None


async def new_team(gateway):
    created = (await gateway.post("/api/eval/team", json={})).json()
    return created["team_id"], {"Authorization": f"Bearer {created['api_key']}"}


async def make_prompt(control, team_id, name=None, versions=(V1, V2), **v_kw):
    name = name or f"refund-{uuid.uuid4().hex[:6]}"
    p = (
        await control.post(
            "/api/control/prompts", headers=ADMIN, json={"team_id": team_id, "name": name}
        )
    ).json()
    for i, msgs in enumerate(versions):
        r = await control.post(
            f"/api/control/prompts/{p['id']}/versions",
            headers=ADMIN,
            json={
                "messages": msgs,
                "note": f"v{i + 1}",
                "label": "production" if i == 0 else "staging",
                **v_kw,
            },
        )
        assert r.status_code == 200, r.text
    return p["id"], name


def capture(monkeypatch, name="mock-a"):
    p = providers()[name]
    seen = []
    orig = p.complete

    async def complete(body, model):
        seen.append(json.loads(json.dumps(body)))
        return await orig(body, model)

    monkeypatch.setattr(p, "complete", complete)
    return seen


async def chat(gateway, h, **body):
    return await gateway.post("/v1/chat/completions", headers=h, json=body)


# --- registry basics -------------------------------------------------------------------


def test_detect_and_render():
    assert registry.detect_variables(V2) == ["question", "order_id"]
    pv = registry.PromptVersion("p", "x", 2, V2, ("question", "order_id"), {}, None)
    out = registry.render(pv, {"question": "Where?", "order_id": 4521, "extra": 1})
    assert out[1]["content"] == "Where? (order 4521)"
    assert V2[1]["content"] == "{{question}} (order {{order_id}})"  # template untouched
    with pytest.raises(APIError) as e:
        registry.render(pv, {"question": "Where?"})
    assert e.value.status == 400 and "order_id" in e.value.message


async def test_create_versions_labels_and_history(gateway, control):
    team_id, _ = await new_team(gateway)
    pid, name = await make_prompt(control, team_id)
    p = (await control.get(f"/api/control/prompts/{pid}", headers=ADMIN)).json()
    assert [v["version"] for v in p["versions"]] == [1, 2]
    assert p["labels"] == {"production": 1, "staging": 2}
    assert p["versions"][1]["variables"] == ["question", "order_id"]
    r = await control.post(
        "/api/control/prompts", headers=ADMIN, json={"team_id": team_id, "name": name}
    )
    assert r.status_code == 409
    bad = await control.post(
        f"/api/control/prompts/{pid}/versions",
        headers=ADMIN,
        json={"messages": [{"role": "robot", "content": "x"}]},
    )
    assert bad.status_code == 400
    bad = await control.post(
        f"/api/control/prompts/{pid}/versions",
        headers=ADMIN,
        json={"messages": V1, "params": {"api_key": "x"}},
    )
    assert bad.status_code == 400


# --- prompts through the gateway -------------------------------------------------------


async def test_gateway_renders_production_version(gateway, control, monkeypatch):
    team_id, h = await new_team(gateway)
    _, name = await make_prompt(control, team_id)
    seen = capture(monkeypatch)
    r = await chat(
        gateway,
        h,
        model="mock-a/mock-1",
        prompt={"id": name, "variables": {"question": "Where is my food?"}},
    )
    assert r.status_code == 200 and r.headers["x-tomato-prompt"] == f"{name}@v1"
    assert seen[0]["messages"] == [{"role": "user", "content": "Where is my food?"}]


async def test_explicit_version_label_and_extra_messages(gateway, control, monkeypatch):
    team_id, h = await new_team(gateway)
    _, name = await make_prompt(control, team_id)
    seen = capture(monkeypatch)
    v = {"question": "Refund?", "order_id": "4521"}
    r = await chat(
        gateway,
        h,
        model="mock-a/mock-1",
        prompt={"id": name, "label": "staging", "variables": v},
        messages=[{"role": "user", "content": "Also, hi"}],
    )
    assert r.headers["x-tomato-prompt"] == f"{name}@v2"
    assert [m["content"] for m in seen[0]["messages"]] == [
        V2[0]["content"],
        "Refund? (order 4521)",
        "Also, hi",
    ]
    r = await chat(
        gateway, h, model="mock-a/mock-1", prompt={"id": name, "version": 2, "variables": v}
    )
    assert r.headers["x-tomato-prompt"] == f"{name}@v2"


async def test_promotion_takes_effect_without_deploy(gateway, control):
    team_id, h = await new_team(gateway)
    pid, name = await make_prompt(control, team_id)
    v = {"question": "Refund?", "order_id": "1"}
    first = await chat(gateway, h, model="mock-a/mock-1", prompt={"id": name, "variables": v})
    assert first.headers["x-tomato-prompt"].endswith("@v1")
    r = await control.post(
        f"/api/control/prompts/{pid}/labels",
        headers=ADMIN,
        json={"label": "production", "version": 2, "reason": "eval win"},
    )
    assert r.json()["previous"] == 1 and r.json()["version"] == 2
    await asyncio.sleep(0.25)  # the label cache window (5 s in production, 0.2 s here)
    after = await chat(gateway, h, model="mock-a/mock-1", prompt={"id": name, "variables": v})
    assert after.headers["x-tomato-prompt"].endswith("@v2")
    # rollback is just another promotion, and both are in the audit log
    await control.post(
        f"/api/control/prompts/{pid}/labels",
        headers=ADMIN,
        json={"label": "production", "version": 1, "reason": "rollback"},
    )
    hist = (await control.get(f"/api/control/prompts/{pid}", headers=ADMIN)).json()["history"]
    assert [(x["from"], x["to"]) for x in hist[:2]] == [(2, 1), (1, 2)]


async def test_version_params_and_model_are_defaults(gateway, control, monkeypatch):
    team_id, h = await new_team(gateway)
    _, name = await make_prompt(
        control,
        team_id,
        versions=(V1,),
        model="mock-b/mock-1",
        params={"max_tokens": 77, "temperature": 0.1},
    )
    seen = capture(monkeypatch, "mock-b")
    r = await chat(gateway, h, prompt={"id": name, "variables": {"question": "q"}})
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert seen[0]["max_tokens"] == 77 and seen[0]["temperature"] == 0.1
    await chat(gateway, h, max_tokens=5, prompt={"id": name, "variables": {"question": "q"}})
    assert seen[1]["max_tokens"] == 5  # the request overrides version defaults


async def test_prompt_errors_and_team_isolation(gateway, control):
    team_id, h = await new_team(gateway)
    _, other = await new_team(gateway)
    _, name = await make_prompt(control, team_id)
    r = await chat(gateway, h, prompt={"id": name, "label": "staging", "variables": {}})
    assert r.status_code == 400 and "question" in r.json()["error"]["message"]
    assert (await chat(gateway, h, prompt={"id": "nope"})).status_code == 404
    r = await chat(gateway, other, prompt={"id": name, "variables": {"question": "x"}})
    assert r.status_code == 404  # another team's prompt is invisible


async def test_variables_are_pii_redacted(gateway, control, monkeypatch):
    team_id, h = await new_team(gateway)
    _, name = await make_prompt(control, team_id)
    seen = capture(monkeypatch)
    await chat(
        gateway,
        h,
        model="mock-a/mock-1",
        prompt={"id": name, "variables": {"question": "Call me at 9876543210"}},
    )
    assert "9876543210" not in json.dumps(seen[0]) and "[PHONE_1]" in json.dumps(seen[0])


# --- scorers ----------------------------------------------------------------------------


def test_rule_scorers():
    assert scorers.score_rule(
        "Yes, Refund approved.", "refund approved", {"type": "contains"}
    ).passed
    s = scorers.score_rule("refund approved", ["refund", "4521"], {"type": "contains"})
    assert s.score == 0.5 and not s.passed
    assert scorers.score_rule(" Approve. ", "approve", {"type": "exact"}).passed
    assert scorers.score_rule("ETA 12 min", r"\d+ min", {"type": "regex"}).passed
    out = '```json\n{"decision": "Approve", "amount_inr": 349.0}\n```'
    exp = {"decision": "approve", "amount_inr": 349}
    assert scorers.score_rule(out, exp, {"type": "json_match"}).passed
    s = scorers.score_rule('{"decision": "deny", "amount_inr": 349}', exp, {"type": "json_match"})
    assert s.score == 0.5
    assert not scorers.score_rule("nope", exp, {"type": "json_match"}).passed


def test_judge_parsing():
    assert scorers.parse_judge('{"score": 0.8, "reason": "ok"}').passed
    assert scorers.parse_judge('{"score": 7}').score == 1.0  # clamped
    assert not scorers.parse_judge("no idea").passed
    req = scorers.judge_request("out", "exp", {"type": "llm_judge"}, {"q": 1})
    assert req["response_format"]["json_schema"]["schema"] == scorers.JUDGE_SCHEMA


# --- eval runs -----------------------------------------------------------------------------

CASES = [
    {"variables": {"question": "Where is my order?", "order_id": "4521"}, "expected": ["4521"]},
    {"variables": {"question": "Refund please", "order_id": "7788"}, "expected": ["7788"]},
    {"variables": {"question": "Late delivery", "order_id": "1234"}, "expected": ["1234"]},
]


async def make_dataset(control, team_id, cases=CASES, scorer=None):
    r = await control.post(
        "/api/control/datasets",
        headers=ADMIN,
        json={
            "team_id": team_id,
            "name": f"ds-{uuid.uuid4().hex[:6]}",
            "scorer": scorer or {"type": "contains"},
            "cases": cases,
        },
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


async def finish(run_id):
    pool = await pg_pool.get()
    for _ in range(20):
        stats = await runner.tick(max_seconds=10, run_id=run_id)
        if not stats["remaining"]:
            return
        # skip retry delays (rows re-queued after a transient error)
        await pool.execute(
            "update eval_results set claimed_at = now() where run_id = $1::uuid"
            " and status = 'pending' and claimed_at > now()",
            run_id,
        )
    raise AssertionError("run did not finish")


async def test_compare_v1_v2_across_two_models_then_promote(gateway, control):
    team_id, h = await new_team(gateway)
    pid, name = await make_prompt(control, team_id)
    ds = await make_dataset(control, team_id)
    r = await control.post(
        "/api/control/evals/runs",
        headers=ADMIN,
        json={
            "dataset_id": ds,
            "prompt_id": pid,
            "versions": [1, 2],
            "models": ["mock-a/mock-1", "mock-b/mock-1"],
        },
    )
    assert r.status_code == 200 and r.json()["results"] == 12
    run_id = r.json()["id"]
    await finish(run_id)
    report = (await control.get(f"/api/control/evals/runs/{run_id}", headers=ADMIN)).json()
    assert report["status"] == "done" and report["progress"]["done"] == 12
    cells = {(c["version"], c["model"]): c for c in report["summary"]["cells"]}
    assert len(cells) == 4
    # v1 never mentions the order id (mock echoes the prompt); v2 always does
    assert all(cells[(1, m)]["accuracy"] == 0 for m in ("mock-a/mock-1", "mock-b/mock-1"))
    assert all(cells[(2, m)]["accuracy"] == 1 for m in ("mock-a/mock-1", "mock-b/mock-1"))
    for c in cells.values():
        assert c["latency_p50_ms"] > 0 and c["cost_inr"] > 0 and c["errors"] == 0
        assert c["served_by_other_model"] == 0
    assert report["summary"]["best"]["version"] == 2
    # every eval call went through the gateway: traced under the run's session
    await drain(max_seconds=5)
    n = await (await pg_pool.get()).fetchval(
        "select count(*) from traces where session_id = $1", f"eval:{run_id}"
    )
    assert n == 12
    # promote the winner without a deploy
    await control.post(
        f"/api/control/prompts/{pid}/labels",
        headers=ADMIN,
        json={"label": "production", "version": 2},
    )
    await asyncio.sleep(0.25)
    out = await chat(
        gateway, h, model="mock-a/mock-1", prompt={"id": name, "variables": CASES[0]["variables"]}
    )
    assert out.headers["x-tomato-prompt"].endswith("@v2")


async def test_concurrent_ticks_never_double_process(gateway, control, monkeypatch):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id)
    ds = await make_dataset(control, team_id)
    calls = {"n": 0}
    p = providers()["mock-a"]
    orig = p.complete

    async def counted(body, model):
        calls["n"] += 1
        await asyncio.sleep(0.01)
        return await orig(body, model)

    monkeypatch.setattr(p, "complete", counted)
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={
                "dataset_id": ds,
                "prompt_id": pid,
                "versions": [1, 2],
                "models": ["mock-a/mock-1"],
            },
        )
    ).json()
    await asyncio.gather(*(runner.tick(max_seconds=10, run_id=run["id"]) for _ in range(3)))
    assert calls["n"] == 6  # 3 cases x 2 versions, each exactly once


async def test_stale_claims_are_reclaimed(gateway, control):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id)
    ds = await make_dataset(control, team_id, cases=CASES[:1])
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
        )
    ).json()
    pool = await pg_pool.get()
    await pool.execute(
        "update eval_results set status='running', attempts=1,"
        " claimed_at = now() - interval '10 minutes' where run_id=$1::uuid",
        run["id"],
    )
    await finish(run["id"])
    status = await pool.fetchval("select status from eval_results where run_id=$1::uuid", run["id"])
    assert status == "done"


async def test_fallback_off_reports_errors_instead_of_other_models(gateway, control, monkeypatch):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id, versions=(V1,))
    ds = await make_dataset(control, team_id, cases=CASES[:1])

    async def down(body, model):
        raise ProviderError("mock-a", "down", kind="server_error", status=500)

    monkeypatch.setattr(providers()["mock-a"], "complete", down)
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
        )
    ).json()
    await finish(run["id"])
    report = (await control.get(f"/api/control/evals/runs/{run['id']}", headers=ADMIN)).json()
    assert report["summary"]["cells"][0]["errors"] == 1  # never silently served by mock-b
    assert "HTTP 503" in report["results"][0]["error"]
    attempts = await (await pg_pool.get()).fetchval(
        "select attempts from eval_results where run_id=$1::uuid", run["id"]
    )
    assert attempts == runner.MAX_ATTEMPTS  # retried as transient before giving up


async def test_llm_judge_scorer(gateway, control, monkeypatch):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id, versions=(V1,))
    ds = await make_dataset(
        control, team_id, cases=CASES[:1], scorer={"type": "llm_judge", "model": "mock-b/mock-1"}
    )
    p = providers()["mock-b"]
    orig = p.complete

    async def judge(body, model):
        out = await orig(body, model)
        if body.get("response_format"):
            out["choices"][0]["message"]["content"] = '{"score": 0.75, "reason": "close"}'
        return out

    monkeypatch.setattr(p, "complete", judge)
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
        )
    ).json()
    await finish(run["id"])
    report = (await control.get(f"/api/control/evals/runs/{run['id']}", headers=ADMIN)).json()
    assert report["results"][0]["score"] == 0.75 and report["results"][0]["passed"]
    assert report["summary"]["cells"][0]["judge_cost_inr"] > 0


async def test_run_validation(gateway, control):
    team_id, _ = await new_team(gateway)
    other_team, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id)
    ds = await make_dataset(control, team_id)
    other_ds = await make_dataset(control, other_team)

    async def create(**kw):
        body = {"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]}
        return await control.post("/api/control/evals/runs", headers=ADMIN, json={**body, **kw})

    assert (await create(models=["nope/model"])).status_code == 400
    assert (await create(versions=[9])).status_code == 400
    assert (await create(dataset_id=other_ds)).status_code == 400
    bad = await control.post(
        "/api/control/datasets",
        headers=ADMIN,
        json={"team_id": team_id, "name": "x", "scorer": {"type": "vibes"}},
    )
    assert bad.status_code == 400


async def test_eval_key_is_derived_not_stored(gateway, control):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id, versions=(V1,))
    ds = await make_dataset(control, team_id, cases=CASES[:1])
    await control.post(
        "/api/control/evals/runs",
        headers=ADMIN,
        json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
    )
    key = runner.eval_key(team_id)
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        "select key_hash, name from api_keys where team_id=$1::uuid and name='eval-runner'", team_id
    )
    assert row is not None and key not in json.dumps(dict(row), default=str)


async def test_worker_tick_endpoint_and_watch_advances(gateway, control, worker):
    assert (await worker.post("/internal/evals/tick")).status_code == 401
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id, versions=(V1,))
    ds = await make_dataset(control, team_id, cases=CASES[:2])
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
        )
    ).json()
    report = (await control.get(f"/api/control/evals/runs/{run['id']}", headers=ADMIN)).json()
    assert report["status"] == "done"  # viewing an unfinished run advanced it
    r = await worker.post("/internal/evals/tick?max_seconds=1", headers=WORKER)
    assert r.status_code == 200 and "remaining" in r.json()


async def test_rate_limited_case_is_retried_not_failed(gateway, control, monkeypatch):
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id, versions=(V1,))
    ds = await make_dataset(control, team_id, cases=CASES[:1])
    p = providers()["mock-a"]
    orig = p.complete
    calls = {"n": 0}

    async def flaky(body, model):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderError(
                "mock-a", "slow down", kind="rate_limited", status=429, retry_after=60
            )
        return await orig(body, model)

    monkeypatch.setattr(p, "complete", flaky)
    run = (
        await control.post(
            "/api/control/evals/runs",
            headers=ADMIN,
            json={"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]},
        )
    ).json()
    await runner.tick(max_seconds=5, run_id=run["id"])
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        "select status, claimed_at > now() as delayed from eval_results where run_id=$1::uuid",
        run["id"],
    )
    assert row["status"] == "pending" and row["delayed"]  # queued again, not scored
    await pool.execute(
        "update eval_results set claimed_at = now() where run_id=$1::uuid", run["id"]
    )  # skip the wait
    await finish(run["id"])
    report = (await control.get(f"/api/control/evals/runs/{run['id']}", headers=ADMIN)).json()
    assert report["results"][0]["status"] == "done" and report["summary"]["cells"][0]["errors"] == 0
