"""Gateway (data plane) service."""

import logging
import os
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from tomato.errors import APIError, install_error_handlers
from tomato.gateway import eval_hooks
from tomato.gateway.auth import Principal, authenticate
from tomato.gateway.chat import handle_chat
from tomato.gateway.timing import TimingMiddleware
from tomato.observability.trace import TraceContext, emit
from tomato.providers import available_models

log = logging.getLogger("tomato.gateway")

app = FastAPI(title="Tomato AI Gateway", version="0.1.0")
app.add_middleware(TimingMiddleware)
install_error_handlers(app)
app.include_router(eval_hooks.router)


LANDING = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def landing() -> FileResponse:
    """What a person opening the live link sees: what this is, where to go, how to call it."""
    return FileResponse(LANDING, media_type="text/html")


@app.get("/healthz")
async def healthz() -> dict:
    # RENDER_GIT_COMMIT (Render) / VERCEL_GIT_COMMIT_SHA (Vercel): which build is live.
    commit = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("VERCEL_GIT_COMMIT_SHA")
    return {"ok": True, "service": "gateway", "commit": commit[:7] if commit else None}


@app.get("/v1/models")
async def list_models(_: Principal = Depends(authenticate)) -> dict:
    ids = ["auto"] + [m.id for m in available_models()]
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "owned_by": "tomato"} for i in ids],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, principal: Principal = Depends(authenticate)):
    ctx = TraceContext.start(request, f"req_{uuid.uuid4().hex}", "chat.completions")
    ctx.team_id, ctx.key_id = principal.team_id, principal.key_id
    ctx.routing_policy = principal.routing_policy
    try:
        return await handle_chat(request, principal, ctx)
    except APIError as e:
        ctx.fail(e)
        return _traced_error(ctx, e)
    except Exception:  # a bug: still return an OpenAI-shaped 500 and keep the trace
        log.exception("unhandled error in chat completions (%s)", ctx.request_id)
        err = APIError(500, "Internal gateway error.", "api_error", "internal_error")
        ctx.fail(err)
        return _traced_error(ctx, err)


def _traced_error(ctx: TraceContext, err: APIError) -> JSONResponse:
    headers = {**ctx.response_headers, **err.headers, "X-Request-Id": ctx.request_id}
    return JSONResponse(
        err.body(), status_code=err.status, headers=headers, background=BackgroundTask(emit, ctx)
    )
