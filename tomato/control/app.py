"""Control plane + admin UI service: teams, keys, budgets, policies, prompts."""

from fastapi import FastAPI

from tomato.errors import install_error_handlers

app = FastAPI(title="Tomato Control Plane", version="0.1.0")
install_error_handlers(app)


@app.get("/api/control/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "control-plane"}
