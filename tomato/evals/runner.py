"""Eval runs: prompt versions x models x dataset cases, executed through the gateway.

Each (case, version, model) is a row in eval_results that doubles as a work item. A tick
claims pending rows with FOR UPDATE SKIP LOCKED (safe to run concurrently), calls the
gateway like any client and scores the output. A row stuck "running" for 5 minutes
(crashed tick) is reclaimed. A rate limit or provider outage (429/5xx from the gateway)
puts the row back in the queue with a growing delay; after 3 attempts it is an error.
When every row of a run is finished, the run is summarized.

Vercel Hobby has no background workers, so ticks are driven by: the worker endpoint
(GitHub Actions cron), the control plane while someone watches a run (drain-on-read), and
scripts/run_evals.py locally.

Requests use a per-team eval key derived from WORKER_SECRET (HMAC): nothing secret is
stored, rotating WORKER_SECRET revokes it, and spend lands on the owning team's budget.
They pin the model with fallback off (so a comparison never silently measures a different
model), skip the cache, and carry X-Tomato-Session: eval:<run id> for the traces.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import httpx

from tomato.config import get_settings
from tomato.errors import APIError, invalid_request
from tomato.evals import scorers
from tomato.keys import display_prefix, hash_key
from tomato.providers import available_models
from tomato.resources import pg_pool, redis_client

log = logging.getLogger("tomato.evals")

STALE_CLAIM = "5 minutes"
MAX_ATTEMPTS = 3

RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


class GatewayError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


# Tests inject an ASGI transport here; production talks to GATEWAY_URL.
client_factory: Callable[[], httpx.AsyncClient] | None = None


def eval_key(team_id: str) -> str:
    digest = hmac.new(
        get_settings().worker_secret.encode(), f"eval-runner:{team_id}".encode(), hashlib.sha256
    ).digest()
    return "tmt_eval_" + base64.urlsafe_b64encode(digest).decode().rstrip("=")


async def ensure_eval_key(team_id: str) -> None:
    key = eval_key(team_id)
    pool = await pg_pool.get()
    await pool.execute(
        "insert into api_keys (team_id, name, key_prefix, key_hash, rpm)"
        " values ($1::uuid, 'eval-runner', $2, $3, 600) on conflict (key_hash) do nothing",
        team_id,
        display_prefix(key),
        hash_key(key),
    )


def _client() -> httpx.AsyncClient:
    if client_factory is not None:
        return client_factory()
    s = get_settings()
    return httpx.AsyncClient(base_url=s.gateway_url, timeout=s.eval_request_timeout_s)


# --- creating runs ---------------------------------------------------------------------


async def create_run(
    dataset_id: str, prompt_id: str, versions: list[int], models: list[str]
) -> dict[str, Any]:
    s = get_settings()
    if not versions or not models:
        raise invalid_request("Give at least one version and one model.")
    known = {m.id for m in available_models()}
    unknown = [m for m in models if m not in known]
    if unknown:
        raise invalid_request(f"Unknown or unavailable models: {', '.join(unknown)}", "models")
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        ds = await conn.fetchrow(
            "select team_id from eval_datasets where id = $1::uuid", dataset_id
        )
        pr = await conn.fetchrow("select team_id, name from prompts where id = $1::uuid", prompt_id)
        if ds is None or pr is None:
            raise APIError(404, "Dataset or prompt not found.", "not_found_error")
        if ds["team_id"] != pr["team_id"]:
            raise invalid_request("Dataset and prompt must belong to the same team.")
        have = {
            r["version"]
            for r in await conn.fetch(
                "select version from prompt_versions where prompt_id = $1::uuid", prompt_id
            )
        }
        missing = [v for v in versions if v not in have]
        if missing:
            raise invalid_request(f"Prompt has no version(s) {missing}.", "versions")
        cases = await conn.fetch(
            "select id from eval_cases where dataset_id = $1::uuid order by position", dataset_id
        )
        if not cases:
            raise invalid_request("Dataset has no cases.", "dataset_id")
        total = len(cases) * len(versions) * len(models)
        if total > s.eval_max_results_per_run:
            raise invalid_request(
                f"Run too large: {total} results (max {s.eval_max_results_per_run})."
            )
        run_id = await conn.fetchval(
            "insert into eval_runs (team_id, dataset_id, prompt_id, versions, models)"
            " values ($1, $2::uuid, $3::uuid, $4, $5) returning id",
            ds["team_id"],
            dataset_id,
            prompt_id,
            versions,
            models,
        )
        await conn.executemany(
            "insert into eval_results (run_id, case_id, version, model) values ($1, $2, $3, $4)",
            [(run_id, c["id"], v, m) for c in cases for v in versions for m in models],
        )
    await ensure_eval_key(str(ds["team_id"]))
    await mark_pending()
    return {"id": str(run_id), "results": total, "status": "queued"}


# --- "is there work?" flag: lets idle background ticks skip Postgres entirely ---------------

PENDING_KEY = "tomato:evals:pending"
# Delete the flag only if no new run set it while the tick was running.
_CLEAR_IF_UNCHANGED = """
if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end
return 0
"""
_last_full_check = 0.0


async def mark_pending() -> None:
    redis = await redis_client.get()
    await redis.incr(PENDING_KEY)


async def tick_if_pending(max_seconds: float = 8.0) -> dict[str, Any] | None:
    """Background tick: query Postgres only when a run was queued, or once per idle period."""
    global _last_full_check
    redis = await redis_client.get()
    seen = await redis.get(PENDING_KEY)
    now = time.monotonic()
    due = _last_full_check == 0.0 or now - _last_full_check >= get_settings().bg_eval_idle_check_s
    if seen is None and not due:
        return None
    _last_full_check = now
    stats = await tick(max_seconds=max_seconds)
    if stats["remaining"]:
        if seen is None:
            await mark_pending()  # found work without a flag: keep ticking until it is done
    elif seen is not None:
        await redis.eval(_CLEAR_IF_UNCHANGED, 1, PENDING_KEY, seen)
    return stats


# --- executing ---------------------------------------------------------------------------


CLAIM_SQL = f"""
update eval_results r set status = 'running', claimed_at = now(), attempts = r.attempts + 1
where r.id in (
    select id from eval_results
    where ($1::uuid is null or run_id = $1::uuid)
      and ((status = 'pending' and (claimed_at is null or claimed_at <= now()))
           or (status = 'running' and claimed_at < now() - interval '{STALE_CLAIM}'))
    order by run_id, id
    for update skip locked
    limit $2
)
returning r.*
"""


async def _call(client: httpx.AsyncClient, key: str, run_id: str, body: dict) -> dict[str, Any]:
    started = time.perf_counter()
    r = await client.post(
        "/v1/chat/completions",
        json=body,
        headers={
            "Authorization": f"Bearer {key}",
            "X-Tomato-Cache": "skip",
            "X-Tomato-Fallback": "off",
            "X-Tomato-Session": f"eval:{run_id}",
        },
    )
    latency = (time.perf_counter() - started) * 1000
    try:
        data = r.json()
    except json.JSONDecodeError:
        data = {}
    if r.status_code != 200:
        msg = (data.get("error") or {}).get("message") or r.text[:200]
        raise GatewayError(r.status_code, msg)
    msg = data["choices"][0]["message"]
    content = msg.get("content")
    if not content and msg.get("tool_calls"):
        content = json.dumps([tc["function"] for tc in msg["tool_calls"]])
    return {
        "content": content,
        "latency_ms": latency,
        "cost_inr": float(r.headers.get("x-tomato-cost-inr") or 0),
        "tokens": (data.get("usage") or {}).get("total_tokens"),
        "served_model": r.headers.get("x-tomato-model"),
        "request_id": r.headers.get("x-request-id"),
    }


async def _execute(client: httpx.AsyncClient, row, ctx: dict[str, Any]) -> None:
    run = ctx["runs"][row["run_id"]]
    case = ctx["cases"][row["case_id"]]
    key = eval_key(str(run["team_id"]))
    pool = await pg_pool.get()
    body = {
        "model": row["model"],
        "prompt": {
            "id": run["prompt_name"],
            "version": row["version"],
            "variables": case["variables"],
        },
        "messages": case["messages"],
    }
    cfg = case["scorer"] or run["scorer"]
    try:
        out = await _call(client, key, str(row["run_id"]), body)
        judge_cost = 0.0
        if cfg.get("type") == "llm_judge":
            verdict = await _call(
                client,
                key,
                str(row["run_id"]),
                scorers.judge_request(out["content"], case["expected"], cfg, case["variables"]),
            )
            judge_cost = verdict["cost_inr"]
            sc = scorers.parse_judge(verdict["content"])
        else:
            sc = scorers.score_rule(out["content"], case["expected"], cfg)
        await pool.execute(
            """
            update eval_results set status = 'done', output = $2, served_model = $3, score = $4,
                   passed = $5, detail = $6, latency_ms = $7, cost_inr = $8,
                   judge_cost_inr = $9, total_tokens = $10, request_id = $11, error = null,
                   finished_at = now()
            where id = $1
            """,
            row["id"],
            (out["content"] or "")[:8000],
            out["served_model"],
            sc.score,
            sc.passed,
            sc.detail,
            out["latency_ms"],
            out["cost_inr"],
            judge_cost,
            out["tokens"],
            out["request_id"],
        )
    except Exception as e:  # noqa: BLE001 - record and move on
        # Rate limits / provider outages say nothing about the prompt: retry later, with
        # growing delays, instead of scoring the case as a failure. Other errors are final.
        transient = not isinstance(e, GatewayError) or e.status in RETRYABLE_STATUSES
        if transient and row["attempts"] < MAX_ATTEMPTS:
            await pool.execute(
                "update eval_results set status = 'pending', error = $2,"
                " claimed_at = now() + make_interval(secs => $3) where id = $1",
                row["id"],
                f"{type(e).__name__}: {e}"[:500],
                5.0 * row["attempts"],
            )
        else:
            await pool.execute(
                "update eval_results set status = 'error', error = $2, finished_at = now()"
                " where id = $1",
                row["id"],
                f"{type(e).__name__}: {e}"[:500],
            )


async def _context(rows) -> dict[str, Any]:
    pool = await pg_pool.get()
    run_ids = list({r["run_id"] for r in rows})
    case_ids = list({r["case_id"] for r in rows})
    runs = await pool.fetch(
        """
        select r.id, r.team_id, p.name as prompt_name, d.scorer
        from eval_runs r join prompts p on p.id = r.prompt_id
        join eval_datasets d on d.id = r.dataset_id where r.id = any($1::uuid[])
        """,
        run_ids,
    )
    cases = await pool.fetch("select * from eval_cases where id = any($1::uuid[])", case_ids)

    def j(v):
        return json.loads(v) if isinstance(v, str) else v

    return {
        "runs": {r["id"]: {**dict(r), "scorer": j(r["scorer"])} for r in runs},
        "cases": {
            c["id"]: {
                "variables": j(c["variables"]) or {},
                "messages": j(c["messages"]) or [],
                "expected": j(c["expected"]),
                "scorer": j(c["scorer"]),
            }
            for c in cases
        },
    }


async def tick(max_seconds: float = 20.0, run_id: str | None = None) -> dict[str, Any]:
    """Work through queued results until the queue is empty or time is up."""
    s = get_settings()
    started = time.monotonic()
    processed = 0
    pool = await pg_pool.get()
    async with _client() as client:
        while time.monotonic() - started < max_seconds:
            rows = await pool.fetch(CLAIM_SQL, run_id, s.eval_concurrency)
            if not rows:
                break
            await pool.execute(
                "update eval_runs set status = 'running', started_at = coalesce(started_at, now())"
                " where id = any($1::uuid[]) and status = 'queued'",
                list({r["run_id"] for r in rows}),
            )
            ctx = await _context(rows)
            for team_id in {str(r["team_id"]) for r in ctx["runs"].values()}:
                await ensure_eval_key(team_id)
            await asyncio.gather(*(_execute(client, r, ctx) for r in rows))
            processed += len(rows)
    finished = await _finalize(run_id)
    remaining = await pool.fetchval(
        "select count(*) from eval_results where ($1::uuid is null or run_id = $1::uuid)"
        " and status in ('pending', 'running')",
        run_id,
    )
    return {
        "processed": processed,
        "remaining": remaining,
        "finished_runs": finished,
        "seconds": round(time.monotonic() - started, 2),
    }


# --- summaries ---------------------------------------------------------------------------


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 1)


def summarize_rows(rows) -> dict[str, Any]:
    groups: dict[tuple[int, str], list] = defaultdict(list)
    for r in rows:
        groups[(r["version"], r["model"])].append(r)
    cells = []
    for (version, model), rs in sorted(groups.items()):
        done = [r for r in rs if r["status"] == "done"]
        lat = [float(r["latency_ms"]) for r in done if r["latency_ms"] is not None]
        scores = [float(r["score"] or 0) for r in done] + [0.0] * (len(rs) - len(done))
        cost = sum(float(r["cost_inr"] or 0) for r in done)
        judge = sum(float(r["judge_cost_inr"] or 0) for r in done)
        cells.append(
            {
                "version": version,
                "model": model,
                "cases": len(rs),
                "errors": sum(1 for r in rs if r["status"] == "error"),
                "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
                "pass_rate": round(sum(1 for r in done if r["passed"]) / len(rs), 4)
                if rs
                else None,
                "latency_p50_ms": _pct(lat, 50),
                "latency_p95_ms": _pct(lat, 95),
                "cost_inr": round(cost, 6),
                "cost_per_case_inr": round(cost / len(done), 6) if done else None,
                "judge_cost_inr": round(judge, 6),
                "avg_tokens": round(statistics.mean([r["total_tokens"] or 0 for r in done]), 1)
                if done
                else None,
                "served_by_other_model": sum(
                    1 for r in done if r["served_model"] and r["served_model"] != model
                ),
            }
        )
    ranked = sorted(
        (c for c in cells if c["accuracy"] is not None),
        key=lambda c: (-c["accuracy"], c["cost_inr"], c["latency_p50_ms"] or 1e12),
    )
    by_version = {}
    for v in sorted({c["version"] for c in cells}):
        vc = [c for c in cells if c["version"] == v]
        by_version[str(v)] = {
            "accuracy": round(statistics.mean(c["accuracy"] or 0 for c in vc), 4),
            "cost_inr": round(sum(c["cost_inr"] for c in vc), 6),
        }
    return {
        "cells": cells,
        "by_version": by_version,
        "best": {"version": ranked[0]["version"], "model": ranked[0]["model"]} if ranked else None,
    }


async def _finalize(run_id: str | None) -> list[str]:
    pool = await pg_pool.get()
    ready = await pool.fetch(
        """
        select r.id from eval_runs r
        where r.status in ('queued', 'running') and ($1::uuid is null or r.id = $1::uuid)
          and not exists (select 1 from eval_results x where x.run_id = r.id
                          and x.status in ('pending', 'running'))
        """,
        run_id,
    )
    done = []
    for r in ready:
        rows = await pool.fetch("select * from eval_results where run_id = $1", r["id"])
        await pool.execute(
            "update eval_runs set status = 'done', summary = $2::jsonb, finished_at = now()"
            " where id = $1",
            r["id"],
            json.dumps(summarize_rows(rows)),
        )
        done.append(str(r["id"]))
    return done


async def run_report(run_id: str) -> dict[str, Any]:
    pool = await pg_pool.get()
    run = await pool.fetchrow(
        """
        select r.*, p.name as prompt_name, d.name as dataset_name from eval_runs r
        join prompts p on p.id = r.prompt_id join eval_datasets d on d.id = r.dataset_id
        where r.id = $1::uuid
        """,
        run_id,
    )
    if run is None:
        raise APIError(404, "Run not found.", "not_found_error")
    rows = await pool.fetch(
        """
        select x.*, c.position, c.variables, c.expected from eval_results x
        join eval_cases c on c.id = x.case_id where x.run_id = $1::uuid
        order by c.position, x.version, x.model
        """,
        run_id,
    )
    counts = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    summary = run["summary"]
    return {
        "id": str(run["id"]),
        "team_id": str(run["team_id"]),
        "prompt_id": str(run["prompt_id"]),
        "prompt": run["prompt_name"],
        "dataset": run["dataset_name"],
        "versions": list(run["versions"]),
        "models": list(run["models"]),
        "status": run["status"],
        "progress": {"total": len(rows), **counts},
        "summary": (json.loads(summary) if isinstance(summary, str) else summary)
        or summarize_rows(rows),
        "created_at": run["created_at"].isoformat(),
        "finished_at": run["finished_at"].isoformat() if run["finished_at"] else None,
        "results": [
            {
                "case": r["position"],
                "version": r["version"],
                "model": r["model"],
                "status": r["status"],
                "score": r["score"],
                "passed": r["passed"],
                "detail": r["detail"],
                "output": (r["output"] or "")[:500],
                "latency_ms": r["latency_ms"],
                "cost_inr": float(r["cost_inr"]) if r["cost_inr"] is not None else None,
                "error": r["error"],
                "request_id": r["request_id"],
            }
            for r in rows
        ],
    }
