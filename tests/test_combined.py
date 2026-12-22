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
