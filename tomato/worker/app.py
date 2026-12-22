"""Background work as HTTP endpoints (trace drain now; eval jobs and shadow traffic later).

Vercel Hobby has no always-on processes, so these are triggered by a GitHub Actions
cron, by the dashboard before it reads traces, and by self-chaining for long eval runs.
All endpoints require `Authorization: Bearer <WORKER_SECRET>`.
"""

import hmac

from fastapi import Depends, FastAPI, Request

from tomato.config import get_settings
from tomato.errors import APIError, install_error_handlers
from tomato.observability.drain import drain, queue_stats

app = FastAPI(title="Tomato Worker", version="0.1.0")
install_error_handlers(app)


def require_worker_secret(request: Request) -> None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    secret = get_settings().worker_secret
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), secret.encode()):
        raise APIError(401, "Worker secret required.", "authentication_error", "unauthorized")


@app.get("/internal/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "worker"}


@app.api_route(
    "/internal/traces/drain", methods=["GET", "POST"], dependencies=[Depends(require_worker_secret)]
)
async def drain_traces(max_seconds: float = 20.0) -> dict:
    return await drain(max_seconds=min(max(max_seconds, 0.5), 250.0))


@app.get("/internal/traces/stats", dependencies=[Depends(require_worker_secret)])
async def trace_stats() -> dict:
    return await queue_stats()


@app.api_route(
    "/internal/cache/sweep", methods=["GET", "POST"], dependencies=[Depends(require_worker_secret)]
)
async def sweep_cache() -> dict:
    from tomato.cache.semantic import sweep_expired

    return {"deleted": await sweep_expired()}


@app.api_route(
    "/internal/evals/tick", methods=["GET", "POST"], dependencies=[Depends(require_worker_secret)]
)
async def evals_tick(max_seconds: float = 40.0, run_id: str | None = None) -> dict:
    from tomato.evals.runner import tick

    return await tick(max_seconds=min(max(max_seconds, 1.0), 250.0), run_id=run_id)


@app.api_route(
    "/internal/shadow/tick", methods=["GET", "POST"], dependencies=[Depends(require_worker_secret)]
)
async def shadow_tick(max_seconds: float = 40.0) -> dict:
    from tomato.shadow.shadow import tick

    return await tick(max_seconds=min(max(max_seconds, 1.0), 250.0))
