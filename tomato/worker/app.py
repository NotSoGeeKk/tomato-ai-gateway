"""Background work as HTTP endpoints (trace drain, eval jobs).

Vercel Hobby has no always-on processes, so these are triggered by a GitHub Actions
cron, by the dashboard before it reads traces, and by self-chaining for long eval runs.
All endpoints require the WORKER_SECRET bearer token. Filled in from M7.
"""

from fastapi import FastAPI

from tomato.errors import install_error_handlers

app = FastAPI(title="Tomato Worker", version="0.1.0")
install_error_handlers(app)


@app.get("/internal/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "worker"}
