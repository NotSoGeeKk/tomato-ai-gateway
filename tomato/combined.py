"""All four services behind one origin, routed by path exactly like vercel.json does on Vercel.

For local end-to-end runs (scripts/smoke_test.py) and as a single-process dev server:
    uv run uvicorn tomato.combined:app --port 8020
"""

from starlette.types import Receive, Scope, Send

from tomato.agent.app import app as agent_app
from tomato.control.app import app as control_app
from tomato.gateway.app import app as gateway_app
from tomato.worker.app import app as worker_app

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


async def app(scope: Scope, receive: Receive, send: Send) -> None:
    if scope["type"] == "lifespan":
        await gateway_app(scope, receive, send)
        return
    path = scope.get("path", "")
    for prefix, target in ROUTES:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            await target(scope, receive, send)
            return
    await gateway_app(scope, receive, send)  # gateway answers 404s in OpenAI error shape
