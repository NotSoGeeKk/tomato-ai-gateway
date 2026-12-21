"""Control plane + admin UI service: dashboard and traces now; teams, keys, budgets,
policies and prompts in later milestones."""

import logging
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from tomato.control import metrics
from tomato.control.admin_auth import COOKIE, is_admin, require_admin, session_value, token_ok
from tomato.errors import APIError, install_error_handlers
from tomato.observability.drain import drain, queue_stats
from tomato.resources import pg_pool

log = logging.getLogger("tomato.control")

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Tomato Control Plane", version="0.1.0")
install_error_handlers(app)

admin = [Depends(require_admin)]


@app.get("/api/control/healthz")
async def healthz() -> dict:
    return {"ok": True, "service": "control-plane"}


# --- admin UI --------------------------------------------------------------------------


def _page(name: str) -> HTMLResponse:
    return HTMLResponse((STATIC / name).read_text(), headers={"Cache-Control": "no-store"})


@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
async def admin_home(request: Request) -> Response:
    if not is_admin(request):
        return RedirectResponse("/admin/login", status_code=303)
    return _page("dashboard.html")


@app.get("/admin/login", include_in_schema=False)
async def login_page() -> HTMLResponse:
    return _page("login.html")


@app.post("/admin/login", include_in_schema=False)
async def login(request: Request) -> Response:
    form = parse_qs((await request.body()).decode(errors="replace"))
    token = (form.get("token") or [""])[0].strip()
    if not token or not token_ok(token):
        return RedirectResponse("/admin/login?error=1", status_code=303)
    resp = RedirectResponse("/admin", status_code=303)
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    resp.set_cookie(
        COOKIE,
        session_value(),
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/admin/logout", include_in_schema=False)
async def logout() -> Response:
    resp = RedirectResponse("/admin/login", status_code=303)
    resp.delete_cookie(COOKIE, path="/")
    return resp


# --- observability API ---------------------------------------------------------------


@app.get("/api/control/metrics", dependencies=admin)
async def get_metrics(
    window: str = Query("1h", pattern="^(1h|24h|7d)$"),
    team_id: str | None = Query(None, pattern="^[0-9a-fA-F-]{36}$"),
    fresh: bool = True,
) -> dict:
    drained = None
    if fresh:
        # Pull queued traces in first so the dashboard is current (bounded: 2 s).
        try:
            drained = await drain(max_seconds=2.0)
        except Exception as e:  # noqa: BLE001 - a stale dashboard beats a broken one
            log.warning("pre-read drain failed: %s", type(e).__name__)
    data = await metrics.dashboard(window, team_id)
    try:
        data["queue"] = await queue_stats()
    except Exception:  # noqa: BLE001
        data["queue"] = None
    data["drained"] = drained
    return data


@app.get("/api/control/traces", dependencies=admin)
async def get_traces(
    limit: int = 50,
    team_id: str | None = Query(None, pattern="^[0-9a-fA-F-]{36}$"),
    session_id: str | None = None,
    status: str | None = Query(None, pattern="^(ok|error|stream_error)$"),
) -> dict:
    return {
        "data": await metrics.list_traces(
            limit=limit, team_id=team_id, session_id=session_id, status=status
        )
    }


@app.get("/api/control/traces/{request_id}", dependencies=admin)
async def get_trace(request_id: str) -> dict:
    trace = await metrics.get_trace(request_id)
    if trace is None:
        raise APIError(404, "Trace not found (it may still be queued).", "not_found_error")
    return trace


@app.get("/api/control/teams", dependencies=admin)
async def list_teams() -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        "select id, name, routing_policy, budget_inr, created_at"
        " from teams order by created_at desc"
    )
    return {
        "data": [
            {
                "id": str(r["id"]),
                "name": r["name"],
                "routing_policy": r["routing_policy"],
                "budget_inr": float(r["budget_inr"]) if r["budget_inr"] is not None else None,
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
    }
