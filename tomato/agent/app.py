"""Reference refund agent service: chat API + a small demo page. It is a CLIENT of the
gateway (separate service, own database schema), not part of the platform."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from tomato.agent import data
from tomato.agent.loop import run_turn
from tomato.control.admin_auth import is_admin
from tomato.errors import install_error_handlers

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Tomato Refund Agent", version="0.1.0")
install_error_handlers(app)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, pattern=r"^conv_[a-f0-9]{16}$")


@app.get("/agent/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "refund-agent"}


@app.get("/agent", include_in_schema=False)
@app.get("/agent/", include_in_schema=False)
async def page() -> HTMLResponse:
    return HTMLResponse((STATIC / "agent.html").read_text(), headers={"Cache-Control": "no-store"})


@app.post("/agent/api/chat")
async def chat(body: ChatIn) -> dict:
    return await run_turn(body.conversation_id, body.message)


@app.get("/agent/api/conversations/{conversation_id}")
async def conversation(conversation_id: str) -> dict:
    conv = await data.load_conversation(conversation_id)
    if conv is None:
        raise HTTPException(404, "Conversation not found")
    return conv


@app.post("/agent/api/reset")
async def reset(request: Request) -> dict:
    """Re-seed the demo orders (timestamps relative to now). Admin only."""
    if not is_admin(request):
        raise HTTPException(401, "Admin token required.")
    return await data.reset_demo_data()
