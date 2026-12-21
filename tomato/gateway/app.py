"""Gateway (data plane) service."""

from fastapi import Depends, FastAPI, Request

from tomato.errors import install_error_handlers
from tomato.gateway import eval_hooks
from tomato.gateway.auth import Principal, authenticate
from tomato.gateway.chat import handle_chat
from tomato.providers import available_models

app = FastAPI(title="Tomato AI Gateway", version="0.1.0")
install_error_handlers(app)
app.include_router(eval_hooks.router)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "gateway"}


@app.get("/v1/models")
async def list_models(_: Principal = Depends(authenticate)) -> dict:
    ids = ["auto"] + [m.id for m in available_models()]
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "owned_by": "tomato"} for i in ids],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, principal: Principal = Depends(authenticate)):
    return await handle_chat(request, principal)
