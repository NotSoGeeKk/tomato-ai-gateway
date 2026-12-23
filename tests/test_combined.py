"""The combined (Render / local) entrypoint: routing like vercel.json + background jobs."""

import asyncio

import httpx

from tomato import combined
from tomato.config import get_settings

_real_sleep = asyncio.sleep  # captured before any test patches asyncio.sleep


async def _fast_sleep(seconds):
    await _real_sleep(min(seconds, 0.02))


async def test_routes_like_vercel():
    transport = httpx.ASGITransport(app=combined.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as c:
        assert (await c.get("/healthz")).json()["service"] == "gateway"
        assert (await c.get("/api/control/healthz")).json()["service"] == "control-plane"
        assert (await c.get("/internal/healthz")).json()["service"] == "worker"
        assert (await c.get("/agent/healthz")).json()["service"] == "refund-agent"
        assert (await c.get("/api/eval/providers")).status_code == 200
        root = await c.get("/")
        assert root.status_code == 200 and "text/html" in root.headers["content-type"]
        assert "Tomato AI Gateway" in root.text and "/v1/chat/completions" in root.text
        r = await c.get("/nope")
        assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"


async def _lifespan_cycle(run_for: float) -> None:
    inbox: asyncio.Queue = asyncio.Queue()
    sent: list[dict] = []

    async def receive():
        return await inbox.get()

    async def send(message):
        sent.append(message)

    await inbox.put({"type": "lifespan.startup"})
    task = asyncio.create_task(combined.app({"type": "lifespan"}, receive, send))
    await _real_sleep(run_for)
    await inbox.put({"type": "lifespan.shutdown"})
    await asyncio.wait_for(task, timeout=5)
    assert [m["type"] for m in sent] == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


async def test_background_jobs_run_and_survive_failures(monkeypatch):
    calls = {"ok": 0, "boom": 0}

    async def ok():
        calls["ok"] += 1

    async def boom():
        calls["boom"] += 1
        raise RuntimeError("job failed")

    monkeypatch.setattr(get_settings(), "background_jobs", True)
    monkeypatch.setattr(combined, "jobs", lambda: [("ok", 0.05, ok), ("boom", 0.05, boom)])
    monkeypatch.setattr(combined.asyncio, "sleep", _fast_sleep)
    await _lifespan_cycle(0.3)
    assert calls["ok"] >= 2 and calls["boom"] >= 2  # a failing job keeps being retried


async def test_no_background_jobs_by_default(monkeypatch):
    called = []
    monkeypatch.setattr(combined, "jobs", lambda: [("x", 0.01, lambda: called.append(1))])
    await _lifespan_cycle(0.1)
    assert called == []


# --- staying inside the free tiers: idle jobs leave Postgres alone; the instance stays awake


async def test_idle_eval_tick_skips_postgres_until_flagged(monkeypatch):
    from tomato.evals import runner
    from tomato.resources import redis_client

    redis = await redis_client.get()
    await redis.delete(runner.PENDING_KEY)
    remaining = {"n": 0}
    ticks = []

    async def fake_tick(max_seconds):
        ticks.append(max_seconds)
        if remaining.get("bump"):  # a new run is queued while this tick runs
            await runner.mark_pending()
        return {"remaining": remaining["n"]}

    monkeypatch.setattr(runner, "tick", fake_tick)
    monkeypatch.setattr(runner, "_last_full_check", 0.0)
    assert await runner.tick_if_pending() is not None  # first tick after start: full check
    assert await runner.tick_if_pending() is None and len(ticks) == 1  # idle: no query

    await runner.mark_pending()  # a run was created
    await runner.tick_if_pending()
    assert len(ticks) == 2 and await redis.get(runner.PENDING_KEY) is None  # done: cleared

    await runner.mark_pending()
    remaining["bump"] = True
    await runner.tick_if_pending()
    assert await redis.get(runner.PENDING_KEY) is not None  # new run during the tick: kept
    remaining["bump"] = False

    await redis.delete(runner.PENDING_KEY)
    monkeypatch.setattr(runner, "_last_full_check", 1.0)  # long ago: the hourly check is due
    remaining["n"] = 3  # work found without a flag (e.g. Redis restarted)
    await runner.tick_if_pending()
    assert await redis.get(runner.PENDING_KEY) is not None  # keeps ticking until done
    await redis.delete(runner.PENDING_KEY)


async def test_creating_an_eval_run_sets_the_flag(gateway, control):
    from tests.conftest import ADMIN
    from tests.test_prompts_evals import make_dataset, make_prompt, new_team
    from tomato.evals import runner
    from tomato.resources import redis_client

    redis = await redis_client.get()
    await redis.delete(runner.PENDING_KEY)
    team_id, _ = await new_team(gateway)
    pid, _ = await make_prompt(control, team_id)
    ds = await make_dataset(control, team_id)
    body = {"dataset_id": ds, "prompt_id": pid, "versions": [1], "models": ["mock-a/mock-1"]}
    r = await control.post("/api/control/evals/runs", headers=ADMIN, json=body)
    assert r.status_code == 200
    assert await redis.get(runner.PENDING_KEY) is not None
    await runner.tick(max_seconds=5)  # finish it so other tests start from an empty queue
    await redis.delete(runner.PENDING_KEY)


def test_keepalive_job_only_with_a_public_url(monkeypatch):
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    monkeypatch.setattr(get_settings(), "keepalive_url", "")
    assert "keepalive" not in [n for n, _, _ in combined.jobs()]
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://x.onrender.com/")
    assert combined.keepalive_url() == "https://x.onrender.com"
    assert "keepalive" in [n for n, _, _ in combined.jobs()]
    monkeypatch.setattr(get_settings(), "keepalive_url", "off")
    assert "keepalive" not in [n for n, _, _ in combined.jobs()]
