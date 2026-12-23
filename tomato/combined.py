"""All four services behind one origin, routed by path exactly like vercel.json does.

This is the production entrypoint on Render (one long-running process) and the local
single-process server:
    uv run uvicorn tomato.combined:app --port 8020

With BACKGROUND_JOBS=true the process also runs the background work that serverless hosts
need a cron for: draining traces into Postgres, advancing eval runs, sweeping expired
cache entries, and pinging its own public URL so a free instance never sleeps. Idle jobs
check Redis first, so an idle app lets the database scale to zero. Each job is isolated: a
failure is logged and retried on the next tick, never crashing the server. The GitHub
Actions cron calls the same endpoints as a backup.
"""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable

import httpx
from starlette.types import Receive, Scope, Send

from tomato.agent.app import app as agent_app
from tomato.config import get_settings
from tomato.control.app import app as control_app
from tomato.gateway.app import app as gateway_app
from tomato.worker.app import app as worker_app

log = logging.getLogger("tomato.combined")


def _configure_logging() -> None:
    """Uvicorn only configures its own loggers; give the app's loggers a handler so INFO
    (jobs started) and WARNING (circuit opened, trace dropped) reach the host's log stream."""
    app_log = logging.getLogger("tomato")
    if not app_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
        app_log.addHandler(handler)
        app_log.setLevel(logging.INFO)
        app_log.propagate = False
    # Every request is already a trace; uvicorn's access line is redundant.
    logging.getLogger("uvicorn.access").disabled = not get_settings().access_log


_configure_logging()

# Same order and prefixes as the vercel.json rewrites.
ROUTES = (
    ("/agent", agent_app),
    ("/v1/", gateway_app),
    ("/api/eval/", gateway_app),
    ("/healthz", gateway_app),
    ("/api/control/", control_app),
    ("/admin", control_app),
    ("/internal/", worker_app),
)


async def _drain() -> None:
    from tomato.observability.drain import drain

    await drain(max_seconds=4.0)


async def _evals() -> None:
    from tomato.evals.runner import tick_if_pending

    await tick_if_pending(max_seconds=8.0)


async def _shadow() -> None:
    from tomato.shadow.shadow import tick

    await tick(max_seconds=8.0)


async def _sweep() -> None:
    from tomato.cache.semantic import sweep_expired

    await sweep_expired()


def jobs() -> list[tuple[str, float, Callable[[], Awaitable[None]]]]:
    s = get_settings()
    return [
        ("trace-drain", s.bg_trace_drain_every_s, _drain),
        ("eval-tick", s.bg_eval_tick_every_s, _evals),
        ("cache-sweep", s.bg_cache_sweep_every_s, _sweep),
        ("shadow", s.bg_shadow_every_s, _shadow),
        *([("keepalive", s.keepalive_every_s, _keepalive)] if keepalive_url() else []),
    ]


def keepalive_url() -> str:
    url = get_settings().keepalive_url or os.environ.get("RENDER_EXTERNAL_URL", "")
    return "" if url.lower() == "off" else url.rstrip("/")


async def _keepalive() -> None:
    # A request to our own public URL comes back in through the host's edge, which counts
    # as inbound traffic, so a free instance never reaches its 15-minute sleep timer.
    async with httpx.AsyncClient(timeout=30) as client:
        await client.get(f"{keepalive_url()}/healthz")


async def _run_forever(name: str, every: float, fn: Callable[[], Awaitable[None]]) -> None:
    await asyncio.sleep(1.0)  # let the server finish starting
    while True:
        try:
            await fn()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - keep the loop alive
            log.exception("background job %s failed; retrying in %.0fs", name, every)
        await asyncio.sleep(every)


async def _lifespan(receive: Receive, send: Send) -> None:
    tasks: list[asyncio.Task] = []
    while True:
        message = await receive()
        if message["type"] == "lifespan.startup":
            if get_settings().background_jobs:
                tasks = [
                    asyncio.create_task(_run_forever(n, every, fn), name=f"bg:{n}")
                    for n, every, fn in jobs()
                ]
                log.info("background jobs started: %s", ", ".join(t.get_name() for t in tasks))
            await send({"type": "lifespan.startup.complete"})
        elif message["type"] == "lifespan.shutdown":
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            from tomato.resources import close_all

            await close_all()
            await send({"type": "lifespan.shutdown.complete"})
            return


async def app(scope: Scope, receive: Receive, send: Send) -> None:
    if scope["type"] == "lifespan":
        await _lifespan(receive, send)
        return
    path = scope.get("path", "")
    for prefix, target in ROUTES:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            await target(scope, receive, send)
            return
    await gateway_app(scope, receive, send)  # gateway answers 404s in OpenAI error shape
