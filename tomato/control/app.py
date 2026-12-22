"""Control plane + admin UI service: dashboard and traces now; teams, keys, budgets,
policies and prompts in later milestones."""

import json
import logging
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs

from fastapi import Depends, FastAPI, Query, Request
from fastapi import Path as Path_
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from tomato.catalog import REAL_MODELS
from tomato.control import metrics
from tomato.control.admin_auth import COOKIE, is_admin, require_admin, session_value, token_ok
from tomato.errors import APIError, install_error_handlers
from tomato.observability.drain import drain, queue_stats
from tomato.providers import available_models, registry
from tomato.resources import pg_pool

log = logging.getLogger("tomato.control")

UUID = "^[0-9a-fA-F-]{36}$"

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


@app.get("/admin/teams", include_in_schema=False)
async def admin_teams(request: Request) -> Response:
    if not is_admin(request):
        return RedirectResponse("/admin/login", status_code=303)
    return _page("teams.html")


@app.get("/admin/shadow", include_in_schema=False)
async def admin_shadow(request: Request) -> Response:
    if not is_admin(request):
        return RedirectResponse("/admin/login", status_code=303)
    return _page("shadow.html")


@app.get("/admin/prompts", include_in_schema=False)
async def admin_prompts(request: Request) -> Response:
    if not is_admin(request):
        return RedirectResponse("/admin/login", status_code=303)
    return _page("prompts.html")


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
async def list_teams(
    q: str | None = Query(None, max_length=80),
    with_usage: bool = False,
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    """Teams, newest first. with_usage adds this period's spend and tokens (one Redis read
    per team, so the list is capped)."""
    pool = await pg_pool.get()
    rows = await pool.fetch(
        """
        select t.*, (select count(*) from api_keys k
                     where k.team_id = t.id and k.revoked_at is null) as active_keys
        from teams t
        where $1::text is null or t.name ilike '%' || $1 || '%'
        order by t.created_at desc limit $2
        """,
        q,
        limit,
    )
    out = []
    for r in rows:
        team = {**_team_out(r), "active_keys": r["active_keys"]}
        if with_usage:
            team["usage"] = await _usage_for(r)
        out.append(team)
    return {"data": out}


async def _usage_for(r) -> dict | None:
    from tomato.gateway import limits

    try:
        return await limits.usage(
            {
                "team_id": str(r["id"]),
                "budget_period": r["budget_period"],
                "budget_inr": float(r["budget_inr"]) if r["budget_inr"] is not None else None,
                "token_budget": r["token_budget"],
            }
        )
    except Exception:  # noqa: BLE001 - a usage read failing must not break the list
        return None


@app.get("/api/control/teams/{team_id}", dependencies=admin)
async def get_team(team_id: str = Path_(pattern=UUID)) -> dict:
    """Everything the admin UI shows for one team: settings, usage, keys, routes."""
    r = await _team_row(team_id)
    keys = (await list_keys(team_id))["data"]
    pool = await pg_pool.get()
    routes = await pool.fetch(
        "select * from routes where team_id = $1::uuid order by name", team_id
    )
    return {
        **_team_out(r),
        "usage": await _usage_for(r),
        "keys": keys,
        "routes": [_route_out(x) for x in routes],
    }


# --- resilience: circuit breakers and routes ----------------------------------------


@app.get("/api/control/breakers", dependencies=admin)
async def get_breakers() -> dict:
    from tomato.gateway import breaker

    states = await breaker.snapshot()
    for p in registry():
        states.setdefault(p, {"state": "closed", "open_for_s": 0, "cooldown_s": 0})
    return {"data": states}


@app.post("/api/control/breakers/reset", dependencies=admin)
async def reset_breakers() -> dict:
    from tomato.gateway import breaker

    await breaker.reset()
    return {"ok": True}


class RouteIn(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    policy: Literal["cheapest", "fastest", "quality", "ordered"]
    models: list[str] = []
    team_id: str | None = Field(default=None, pattern="^[0-9a-fA-F-]{36}$")


def _route_out(r) -> dict:
    return {
        "id": str(r["id"]),
        "team_id": str(r["team_id"]) if r["team_id"] else None,
        "name": r["name"],
        "policy": r["policy"],
        "models": list(r["models"]),
        "updated_at": r["updated_at"].isoformat(),
    }


@app.get("/api/control/routes", dependencies=admin)
async def list_routes() -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch("select * from routes order by team_id nulls first, name")
    return {"data": [_route_out(r) for r in rows]}


@app.put("/api/control/routes", dependencies=admin)
async def upsert_route(body: RouteIn) -> dict:
    known = {m.id for m in available_models()} | {m.id for m in REAL_MODELS}
    unknown = [m for m in body.models if m not in known]
    if unknown:
        raise APIError(
            400,
            f"Unknown model ids: {', '.join(unknown)}",
            "invalid_request_error",
            "unknown_model",
            "models",
        )
    if body.policy == "ordered" and not body.models:
        raise APIError(
            400,
            "Policy 'ordered' needs a models list.",
            "invalid_request_error",
            "invalid_request",
            "models",
        )
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        """
        insert into routes (team_id, name, policy, models) values ($1::uuid, $2, $3, $4)
        on conflict on constraint routes_team_name_key
        do update set policy = excluded.policy, models = excluded.models, updated_at = now()
        returning *
        """,
        body.team_id,
        body.name,
        body.policy,
        body.models,
    )
    return _route_out(row)


@app.delete("/api/control/routes/{route_id}", dependencies=admin)
async def delete_route(route_id: str) -> dict:
    pool = await pg_pool.get()
    deleted = await pool.fetchval("delete from routes where id::text = $1 returning id", route_id)
    if deleted is None:
        raise APIError(404, "Route not found.", "not_found_error")
    return {"ok": True}


# --- teams, keys, budgets and usage ------------------------------------------------------


async def _invalidate_auth(team_id: str | None = None, key_id: str | None = None) -> None:
    """Drop cached auth entries in Redis so the gateway sees changes on its next lookup
    (each gateway instance may still hold its in-process copy for AUTH_CACHE_TTL_S)."""
    from tomato.gateway.auth import redis_auth_key
    from tomato.resources import redis_client

    pool = await pg_pool.get()
    rows = await pool.fetch(
        "select key_hash from api_keys where ($1::uuid is null or team_id = $1::uuid)"
        " and ($2::uuid is null or id = $2::uuid)",
        team_id,
        key_id,
    )
    if rows:
        redis = await redis_client.get()
        await redis.delete(*[redis_auth_key(r["key_hash"]) for r in rows])


async def _team_row(team_id: str):
    pool = await pg_pool.get()
    row = await pool.fetchrow("select * from teams where id = $1::uuid", team_id)
    if row is None:
        raise APIError(404, "Team not found.", "not_found_error")
    return row


def _team_out(r) -> dict:
    return {
        "id": str(r["id"]),
        "name": r["name"],
        "routing_policy": r["routing_policy"],
        "budget_inr": float(r["budget_inr"]) if r["budget_inr"] is not None else None,
        "token_budget": r["token_budget"],
        "budget_period": r["budget_period"],
        "blocked_topics": list(r["blocked_topics"]),
        "cache_enabled": r["cache_enabled"],
        "cache_threshold": round(float(r["cache_threshold"]), 4),  # stored as real (float32)
        "cache_ttl_seconds": r["cache_ttl_seconds"],
        "created_at": r["created_at"].isoformat(),
    }


class TeamCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    routing_policy: Literal["cheapest", "fastest", "quality"] = "cheapest"
    budget_inr: float | None = Field(default=None, ge=0)
    token_budget: int | None = Field(default=None, ge=0)
    budget_period: Literal["day", "month", "total"] = "month"
    blocked_topics: list[str] = []
    rpm: int = Field(default=60, gt=0)


class TeamPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    routing_policy: Literal["cheapest", "fastest", "quality"] | None = None
    budget_inr: float | None = Field(default=None, ge=0)
    token_budget: int | None = Field(default=None, ge=0)
    budget_period: Literal["day", "month", "total"] | None = None
    blocked_topics: list[str] | None = None
    cache_enabled: bool | None = None
    cache_threshold: float | None = Field(default=None, gt=0, le=1)
    cache_ttl_seconds: int | None = Field(default=None, gt=0)


@app.post("/api/control/teams", dependencies=admin)
async def create_team(body: TeamCreate) -> dict:
    from tomato.teams import create_team_with_key

    pool = await pg_pool.get()
    if await pool.fetchval("select 1 from teams where name = $1", body.name):
        raise APIError(409, "A team with that name exists.", "invalid_request_error", "conflict")
    created = await create_team_with_key(
        name=body.name,
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        token_budget=body.token_budget,
        blocked_topics=body.blocked_topics,
        routing_policy=body.routing_policy,
    )
    if body.budget_period != "month":
        await pool.execute(
            "update teams set budget_period = $2 where id = $1::uuid",
            created.team_id,
            body.budget_period,
        )
    team = _team_out(await _team_row(created.team_id))
    return {"team": team, "api_key": created.api_key}  # the key is shown once


@app.patch("/api/control/teams/{team_id}", dependencies=admin)
async def patch_team(team_id: str = Path_(pattern=UUID), body: TeamPatch = ...) -> dict:
    changes = body.model_dump(exclude_unset=True)  # explicit null clears a budget
    if changes.get("name") is None:
        changes.pop("name", None)
    for k in (
        "routing_policy",
        "budget_period",
        "blocked_topics",
        "cache_enabled",
        "cache_threshold",
        "cache_ttl_seconds",
    ):
        if k in changes and changes[k] is None:
            raise APIError(
                400, f"'{k}' cannot be null.", "invalid_request_error", "invalid_request", k
            )
    await _team_row(team_id)
    if changes:
        cols = list(changes)
        sets = ", ".join(f"{c} = ${i + 2}" for i, c in enumerate(cols))
        pool = await pg_pool.get()
        await pool.execute(
            f"update teams set {sets}, updated_at = now() where id = $1::uuid",
            team_id,
            *[changes[c] for c in cols],
        )
        await _invalidate_auth(team_id=team_id)
    return _team_out(await _team_row(team_id))


@app.get("/api/control/teams/{team_id}/usage", dependencies=admin)
async def team_usage(team_id: str = Path_(pattern=UUID)) -> dict:
    from tomato.gateway import limits

    r = await _team_row(team_id)
    return await limits.usage(
        {
            "team_id": team_id,
            "budget_period": r["budget_period"],
            "budget_inr": float(r["budget_inr"]) if r["budget_inr"] is not None else None,
            "token_budget": r["token_budget"],
        }
    )


@app.get("/api/control/teams/{team_id}/keys", dependencies=admin)
async def list_keys(team_id: str = Path_(pattern=UUID)) -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        "select id, name, key_prefix, rpm, created_at, revoked_at from api_keys"
        " where team_id = $1::uuid order by created_at",
        team_id,
    )
    return {
        "data": [
            {
                "id": str(r["id"]),
                "name": r["name"],
                "prefix": r["key_prefix"],
                "rpm": r["rpm"],
                "created_at": r["created_at"].isoformat(),
                "revoked_at": r["revoked_at"].isoformat() if r["revoked_at"] else None,
            }
            for r in rows
        ]
    }


class KeyCreate(BaseModel):
    name: str = Field(default="default", min_length=1, max_length=80)
    rpm: int = Field(default=60, gt=0)


@app.post("/api/control/teams/{team_id}/keys", dependencies=admin)
async def create_key(team_id: str = Path_(pattern=UUID), body: KeyCreate | None = None) -> dict:
    from tomato.keys import display_prefix, generate_key, hash_key

    body = body or KeyCreate()

    await _team_row(team_id)
    key = generate_key()
    pool = await pg_pool.get()
    key_id = await pool.fetchval(
        "insert into api_keys (team_id, name, key_prefix, key_hash, rpm)"
        " values ($1::uuid, $2, $3, $4, $5) returning id",
        team_id,
        body.name,
        display_prefix(key),
        hash_key(key),
        body.rpm,
    )
    return {"id": str(key_id), "api_key": key, "rpm": body.rpm}  # the key is shown once


class KeyPatch(BaseModel):
    rpm: int = Field(gt=0)


@app.patch("/api/control/keys/{key_id}", dependencies=admin)
async def patch_key(key_id: str = Path_(pattern=UUID), body: KeyPatch = ...) -> dict:
    pool = await pg_pool.get()
    if (
        await pool.fetchval(
            "update api_keys set rpm = $2 where id = $1::uuid returning id", key_id, body.rpm
        )
        is None
    ):
        raise APIError(404, "Key not found.", "not_found_error")
    await _invalidate_auth(key_id=key_id)
    return {"id": key_id, "rpm": body.rpm}


@app.post("/api/control/keys/{key_id}/revoke", dependencies=admin)
async def revoke_key(key_id: str = Path_(pattern=UUID)) -> dict:
    pool = await pg_pool.get()
    if (
        await pool.fetchval(
            "update api_keys set revoked_at = coalesce(revoked_at, now())"
            " where id = $1::uuid returning id",
            key_id,
        )
        is None
    ):
        raise APIError(404, "Key not found.", "not_found_error")
    await _invalidate_auth(key_id=key_id)
    return {"id": key_id, "revoked": True}


# --- semantic cache ----------------------------------------------------------------------


@app.get("/api/control/cache", dependencies=admin)
async def cache_stats() -> dict:
    from tomato.cache.semantic import stats

    return {"data": await stats()}


@app.delete("/api/control/cache", dependencies=admin)
async def cache_purge(team_id: str | None = Query(None, pattern=UUID)) -> dict:
    """Drop cached answers (all, or one team's), e.g. after changing a system prompt."""
    from tomato.cache.semantic import purge

    return {"deleted": await purge(team_id)}


# --- prompt registry -----------------------------------------------------------------------


class PromptCreate(BaseModel):
    team_id: str = Field(pattern=UUID)
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    description: str = ""


class VersionCreate(BaseModel):
    messages: list[dict]
    params: dict = {}
    model: str | None = None
    note: str = ""
    label: str | None = None  # e.g. "staging": point a label at the new version right away


class LabelSet(BaseModel):
    label: str = "production"
    version: int = Field(gt=0)
    reason: str = ""


class RenderIn(BaseModel):
    version: int | None = Field(default=None, gt=0)
    label: str | None = None
    variables: dict = {}


@app.get("/api/control/prompts", dependencies=admin)
async def prompts_list(team_id: str | None = Query(None, pattern=UUID)) -> dict:
    from tomato.prompts import registry

    return {"data": await registry.list_prompts(team_id)}


@app.post("/api/control/prompts", dependencies=admin)
async def prompts_create(body: PromptCreate) -> dict:
    from tomato.prompts import registry

    return await registry.create_prompt(body.team_id, body.name, body.description)


@app.get("/api/control/prompts/{prompt_id}", dependencies=admin)
async def prompts_get(prompt_id: str = Path_(pattern=UUID)) -> dict:
    from tomato.prompts import registry

    return await registry.get_prompt(prompt_id)


@app.post("/api/control/prompts/{prompt_id}/versions", dependencies=admin)
async def prompts_add_version(body: VersionCreate, prompt_id: str = Path_(pattern=UUID)) -> dict:
    from tomato.prompts import registry

    if body.model and body.model not in {m.id for m in REAL_MODELS} | {
        m.id for m in available_models()
    }:
        raise APIError(
            400, f"Unknown model '{body.model}'.", "invalid_request_error", "unknown_model", "model"
        )
    return await registry.add_version(
        prompt_id, body.messages, body.params, body.model, body.note, body.label
    )


@app.post("/api/control/prompts/{prompt_id}/labels", dependencies=admin)
async def prompts_set_label(body: LabelSet, prompt_id: str = Path_(pattern=UUID)) -> dict:
    """Promote (or roll back): point a label at a version. No deploy; live within 5 s."""
    from tomato.prompts import registry

    return await registry.set_label(prompt_id, body.label, body.version, reason=body.reason)


@app.post("/api/control/prompts/{prompt_id}/render", dependencies=admin)
async def prompts_render(body: RenderIn, prompt_id: str = Path_(pattern=UUID)) -> dict:
    from tomato.prompts import registry

    p = await registry.get_prompt(prompt_id)
    pv = await registry.resolve(p["team_id"], p["name"], version=body.version, label=body.label)
    return {
        "version": pv.version,
        "messages": registry.render(pv, body.variables),
        "params": pv.params,
        "model": pv.model,
    }


# --- eval datasets and runs ------------------------------------------------------------------


class CaseIn(BaseModel):
    variables: dict = {}
    messages: list[dict] = []
    expected: object = None
    scorer: dict | None = None


class DatasetCreate(BaseModel):
    team_id: str = Field(pattern=UUID)
    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    scorer: dict = {"type": "contains"}
    cases: list[CaseIn] = []


class RunCreate(BaseModel):
    dataset_id: str = Field(pattern=UUID)
    prompt_id: str = Field(pattern=UUID)
    versions: list[int] = Field(min_length=1, max_length=4)
    models: list[str] = Field(min_length=1, max_length=4)


async def _insert_cases(conn, dataset_id, cases: list[CaseIn]) -> int:
    from tomato.evals.scorers import validate_config

    start = await conn.fetchval(
        "select coalesce(max(position), 0) from eval_cases where dataset_id = $1", dataset_id
    )
    for c in cases:
        if c.scorer is not None:
            validate_config(c.scorer)
    await conn.executemany(
        "insert into eval_cases (dataset_id, position, variables, messages, expected, scorer)"
        " values ($1, $2, $3::jsonb, $4::jsonb, $5::jsonb, $6::jsonb)",
        [
            (
                dataset_id,
                start + i + 1,
                json.dumps(c.variables),
                json.dumps(c.messages),
                json.dumps(c.expected),
                json.dumps(c.scorer) if c.scorer else None,
            )
            for i, c in enumerate(cases)
        ],
    )
    return len(cases)


@app.post("/api/control/datasets", dependencies=admin)
async def datasets_create(body: DatasetCreate) -> dict:
    from tomato.evals.scorers import validate_config

    validate_config(body.scorer)
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        if await conn.fetchval(
            "select 1 from eval_datasets where team_id = $1::uuid and name = $2",
            body.team_id,
            body.name,
        ):
            raise APIError(
                409, "A dataset with that name exists.", "invalid_request_error", "conflict"
            )
        ds_id = await conn.fetchval(
            "insert into eval_datasets (team_id, name, description, scorer)"
            " values ($1::uuid, $2, $3, $4::jsonb) returning id",
            body.team_id,
            body.name,
            body.description,
            json.dumps(body.scorer),
        )
        n = await _insert_cases(conn, ds_id, body.cases)
    return {"id": str(ds_id), "cases": n}


@app.post("/api/control/datasets/{dataset_id}/cases", dependencies=admin)
async def datasets_add_cases(cases: list[CaseIn], dataset_id: str = Path_(pattern=UUID)) -> dict:
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        if (
            await conn.fetchval("select 1 from eval_datasets where id = $1::uuid", dataset_id)
            is None
        ):
            raise APIError(404, "Dataset not found.", "not_found_error")
        n = await _insert_cases(conn, dataset_id, cases)
    return {"added": n}


@app.get("/api/control/datasets", dependencies=admin)
async def datasets_list(team_id: str | None = Query(None, pattern=UUID)) -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        "select d.id, d.team_id, d.name, d.description, d.scorer,"
        " (select count(*) from eval_cases c where c.dataset_id = d.id) as cases"
        " from eval_datasets d where $1::uuid is null or d.team_id = $1::uuid order by d.name",
        team_id,
    )
    return {
        "data": [
            {
                "id": str(r["id"]),
                "team_id": str(r["team_id"]),
                "name": r["name"],
                "description": r["description"],
                "scorer": json.loads(r["scorer"]),
                "cases": r["cases"],
            }
            for r in rows
        ]
    }


@app.post("/api/control/evals/runs", dependencies=admin)
async def runs_create(body: RunCreate) -> dict:
    from tomato.evals.runner import create_run

    return await create_run(body.dataset_id, body.prompt_id, body.versions, body.models)


@app.get("/api/control/evals/runs", dependencies=admin)
async def runs_list(prompt_id: str | None = Query(None, pattern=UUID)) -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        """
        select r.id, r.status, r.versions, r.models, r.created_at, r.finished_at, r.summary,
               p.name as prompt, d.name as dataset
        from eval_runs r join prompts p on p.id = r.prompt_id
        join eval_datasets d on d.id = r.dataset_id
        where $1::uuid is null or r.prompt_id = $1::uuid
        order by r.created_at desc limit 50
        """,
        prompt_id,
    )
    return {
        "data": [
            {
                "id": str(r["id"]),
                "status": r["status"],
                "prompt": r["prompt"],
                "dataset": r["dataset"],
                "versions": list(r["versions"]),
                "models": list(r["models"]),
                "best": (json.loads(r["summary"]) or {}).get("best") if r["summary"] else None,
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
    }


@app.get("/api/control/evals/runs/{run_id}", dependencies=admin)
async def runs_get(run_id: str = Path_(pattern=UUID), advance: bool = True) -> dict:
    """Progress + comparison. While a run is unfinished, viewing it also advances it a
    little (bounded), so a watched run makes progress without a background worker."""
    from tomato.evals.runner import run_report, tick

    report = await run_report(run_id)
    if advance and report["status"] in ("queued", "running"):
        await tick(max_seconds=8.0, run_id=run_id)
        report = await run_report(run_id)
    return report


@app.get("/api/control/models", dependencies=admin)
async def models_list() -> dict:
    """Models the gateway can serve right now (providers with keys configured)."""
    return {
        "data": [
            {
                "id": m.id,
                "provider": m.provider,
                "quality": m.quality,
                "input_usd_per_m": m.input_usd_per_m,
                "output_usd_per_m": m.output_usd_per_m,
            }
            for m in available_models()
        ]
    }


# --- shadow traffic (G3) ---------------------------------------------------------------------


class ShadowCreate(BaseModel):
    team_id: str | None = Field(default=None, pattern=UUID)  # None = every team
    candidate_model: str
    sample_rate: float = Field(gt=0, le=1)
    judge_rate: float = Field(default=0.2, ge=0, le=1)
    judge_model: str | None = None
    max_daily: int = Field(default=200, gt=0, le=100_000)
    note: str = ""


class ShadowPatch(BaseModel):
    enabled: bool | None = None
    sample_rate: float | None = Field(default=None, gt=0, le=1)
    judge_rate: float | None = Field(default=None, ge=0, le=1)
    max_daily: int | None = Field(default=None, gt=0, le=100_000)


def _known_model(model_id: str | None, field: str) -> None:
    if model_id is None:
        return
    known = {m.id for m in REAL_MODELS} | {m.id for p in registry().values() for m in p.models}
    if model_id not in known:
        raise APIError(
            400, f"Unknown model '{model_id}'.", "invalid_request_error", "unknown_model", field
        )


@app.get("/api/control/shadow", dependencies=admin)
async def shadow_list() -> dict:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        """
        select c.*, t.name as team_name,
               (select count(*) from shadow_results r where r.config_id = c.id) as results
        from shadow_configs c left join teams t on t.id = c.team_id
        order by c.created_at desc
        """
    )
    return {
        "data": [
            {
                "id": str(r["id"]),
                "team_id": str(r["team_id"]) if r["team_id"] else None,
                "team_name": r["team_name"] or "all teams",
                "candidate_model": r["candidate_model"],
                "sample_rate": round(float(r["sample_rate"]), 4),
                "judge_rate": round(float(r["judge_rate"]), 4),
                "judge_model": r["judge_model"],
                "max_daily": r["max_daily"],
                "enabled": r["enabled"],
                "note": r["note"],
                "results": r["results"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
    }


@app.post("/api/control/shadow", dependencies=admin)
async def shadow_create(body: ShadowCreate) -> dict:
    from tomato.shadow.shadow import clear_cache

    _known_model(body.candidate_model, "candidate_model")
    _known_model(body.judge_model, "judge_model")
    pool = await pg_pool.get()
    if body.team_id:
        await _team_row(body.team_id)
    cid = await pool.fetchval(
        "insert into shadow_configs (team_id, candidate_model, sample_rate, judge_rate,"
        " judge_model, max_daily, note) values ($1::uuid, $2, $3, $4, $5, $6, $7) returning id",
        body.team_id,
        body.candidate_model,
        body.sample_rate,
        body.judge_rate,
        body.judge_model,
        body.max_daily,
        body.note,
    )
    clear_cache()
    return {"id": str(cid), "live_within_s": 15}


@app.patch("/api/control/shadow/{config_id}", dependencies=admin)
async def shadow_patch(body: ShadowPatch, config_id: str = Path_(pattern=UUID)) -> dict:
    from tomato.shadow.shadow import clear_cache

    changes = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None}
    pool = await pg_pool.get()
    if changes:
        cols = list(changes)
        sets = ", ".join(f"{c} = ${i + 2}" for i, c in enumerate(cols))
        done = await pool.fetchval(
            f"update shadow_configs set {sets} where id = $1::uuid returning id",
            config_id,
            *[changes[c] for c in cols],
        )
        if done is None:
            raise APIError(404, "Shadow config not found.", "not_found_error")
        clear_cache()
    return {"id": config_id, "updated": list(changes), "live_within_s": 15}


@app.get("/api/control/shadow/{config_id}/report", dependencies=admin)
async def shadow_report(config_id: str = Path_(pattern=UUID), advance: bool = True) -> dict:
    """Comparison report. Viewing it also works through queued shadow jobs (bounded), so a
    watched comparison makes progress without a background worker."""
    from tomato.shadow.shadow import report, tick

    if advance:
        await tick(max_seconds=8.0)
    data = await report(config_id)
    if not data:
        raise APIError(404, "Shadow config not found.", "not_found_error")
    return data
