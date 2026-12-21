"""Dashboard queries over the traces table.

Definitions (used everywhere, shown in the UI):
  - error:    the gateway failed the request (5xx) or the stream broke mid-way.
  - rejected: a 4xx the gateway returned on purpose (bad request, 429 limits/budgets).
  - latency percentiles: successful requests only, request entry -> last byte.
  - overhead: latency minus time spent waiting on providers (what the gateway adds).
  - provider error rate: includes failed attempts hidden by fallback, so an unhealthy
    provider is visible even when users never saw an error.
"""

import json
from datetime import timedelta
from typing import Any

from tomato.resources import pg_pool

WINDOWS: dict[str, tuple[timedelta, timedelta]] = {
    # window: (lookback, bucket)
    "1h": (timedelta(hours=1), timedelta(minutes=1)),
    "24h": (timedelta(hours=24), timedelta(minutes=15)),
    "7d": (timedelta(days=7), timedelta(hours=2)),
}

ERROR = "(http_status >= 500 or status = 'stream_error')"
REJECTED = "(http_status between 400 and 499)"
SCOPE = "ts >= now() - $1::interval and ($2::uuid is null or team_id = $2::uuid)"
T_SCOPE = "t.ts >= now() - $1::interval and ($2::uuid is null or t.team_id = $2::uuid)"


def _f(v: Any, digits: int = 1) -> float | None:
    return None if v is None else round(float(v), digits)


async def dashboard(window: str, team_id: str | None) -> dict[str, Any]:
    lookback, bucket = WINDOWS[window]
    pool = await pg_pool.get()
    async with pool.acquire() as conn:
        s = await conn.fetchrow(
            f"""
            select count(*) as requests,
                   count(*) filter (where {ERROR}) as errors,
                   count(*) filter (where {REJECTED}) as rejected,
                   percentile_cont(0.5) within group (order by latency_ms)
                       filter (where status = 'ok') as p50,
                   percentile_cont(0.95) within group (order by latency_ms)
                       filter (where status = 'ok') as p95,
                   percentile_cont(0.5) within group (order by overhead_ms)
                       filter (where status = 'ok') as overhead_p50,
                   percentile_cont(0.95) within group (order by overhead_ms)
                       filter (where status = 'ok') as overhead_p95,
                   percentile_cont(0.5) within group (order by ttft_ms)
                       filter (where status = 'ok' and stream) as ttft_p50,
                   coalesce(sum(cost_inr), 0) as spend_inr,
                   coalesce(sum(total_tokens), 0) as tokens,
                   count(*) filter (where cache_hit) as cache_hits,
                   coalesce(sum((metadata->'cache'->>'saved_inr')::numeric)
                       filter (where cache_hit), 0) as saved_inr,
                   count(*) filter (where fallback_count > 0 and status = 'ok') as fell_back
            from traces where {SCOPE}
            """,
            lookback,
            team_id,
        )
        series = await conn.fetch(
            f"""
            select date_bin($3::interval, ts, timestamptz '2000-01-01') as t,
                   count(*) as requests,
                   count(*) filter (where {ERROR}) as errors,
                   percentile_cont(0.5) within group (order by latency_ms)
                       filter (where status = 'ok') as p50,
                   percentile_cont(0.95) within group (order by latency_ms)
                       filter (where status = 'ok') as p95,
                   coalesce(sum(cost_inr), 0) as spend_inr
            from traces where {SCOPE}
            group by 1 order by 1
            """,
            lookback,
            team_id,
            bucket,
        )
        by_team = await conn.fetch(
            f"""
            select t.team_id, coalesce(tm.name, t.team_id::text, 'unknown') as team_name,
                   count(*) as requests,
                   count(*) filter (where {ERROR}) as errors,
                   coalesce(sum(t.cost_inr), 0) as spend_inr,
                   coalesce(sum(t.total_tokens), 0) as tokens,
                   count(*) filter (where t.cache_hit) as cache_hits,
                   percentile_cont(0.95) within group (order by t.latency_ms)
                       filter (where t.status = 'ok') as p95
            from traces t left join teams tm on tm.id = t.team_id
            where {T_SCOPE}
            group by 1, 2 order by spend_inr desc, requests desc
            limit 50
            """,
            lookback,
            team_id,
        )
        by_provider = await conn.fetch(
            f"""
            with scoped as (select * from traces where {SCOPE}),
            served as (
                select provider, count(*) as served,
                       count(*) filter (where status = 'stream_error') as stream_errors,
                       percentile_cont(0.5) within group (order by provider_ms)
                           filter (where status = 'ok') as p50,
                       percentile_cont(0.95) within group (order by provider_ms)
                           filter (where status = 'ok') as p95
                from scoped where provider is not null group by provider
            ),
            failed as (
                select split_part(a->>'model', '/', 1) as provider,
                       count(*) filter (where a->>'error' <> 'chaos') as failed,
                       count(*) filter (where a->>'error' = 'chaos') as chaos
                from scoped, jsonb_array_elements(attempts) a group by 1
            )
            select coalesce(s.provider, f.provider) as provider,
                   coalesce(s.served, 0) as served,
                   coalesce(f.failed, 0) + coalesce(s.stream_errors, 0) as failed,
                   coalesce(f.chaos, 0) as chaos_skips,
                   s.p50, s.p95
            from served s full join failed f on f.provider = s.provider
            order by served desc
            """,
            lookback,
            team_id,
        )

    requests = s["requests"] or 0
    ok = requests - (s["errors"] or 0) - (s["rejected"] or 0)

    def rate(n: int, d: int) -> float | None:
        return round(n / d, 4) if d else None

    return {
        "window": window,
        "bucket_seconds": int(bucket.total_seconds()),
        "lookback_seconds": int(lookback.total_seconds()),
        "summary": {
            "requests": requests,
            "errors": s["errors"],
            "rejected": s["rejected"],
            "error_rate": rate(s["errors"], requests),
            "p50_ms": _f(s["p50"]),
            "p95_ms": _f(s["p95"]),
            "overhead_p50_ms": _f(s["overhead_p50"], 2),
            "overhead_p95_ms": _f(s["overhead_p95"], 2),
            "ttft_p50_ms": _f(s["ttft_p50"]),
            "spend_inr": _f(s["spend_inr"], 4),
            "tokens": int(s["tokens"]),
            "cache_hit_rate": rate(s["cache_hits"], requests),
            "cache_hits": s["cache_hits"],
            "saved_inr": _f(s["saved_inr"], 4),
            "fallback_rate": rate(s["fell_back"], ok),
        },
        "series": [
            {
                "t": r["t"].isoformat(),
                "requests": r["requests"],
                "errors": r["errors"],
                "p50_ms": _f(r["p50"]),
                "p95_ms": _f(r["p95"]),
                "spend_inr": _f(r["spend_inr"], 4),
            }
            for r in series
        ],
        "by_team": [
            {
                "team_id": str(r["team_id"]) if r["team_id"] else None,
                "team_name": r["team_name"],
                "requests": r["requests"],
                "error_rate": rate(r["errors"], r["requests"]),
                "spend_inr": _f(r["spend_inr"], 4),
                "tokens": int(r["tokens"]),
                "cache_hit_rate": rate(r["cache_hits"], r["requests"]),
                "p95_ms": _f(r["p95"]),
            }
            for r in by_team
        ],
        "by_provider": [
            {
                "provider": r["provider"],
                "served": r["served"],
                "failed": r["failed"],
                "chaos_skips": r["chaos_skips"],
                "error_rate": rate(r["failed"], r["served"] + r["failed"]),
                "p50_ms": _f(r["p50"]),
                "p95_ms": _f(r["p95"]),
            }
            for r in by_provider
        ],
    }


TRACE_LIST_COLUMNS = """
    request_id, ts, team_id, model, provider, stream, status, http_status, error_type,
    fallback_count, cache_hit, total_tokens, cost_inr, latency_ms, ttft_ms, overhead_ms,
    session_id
"""


def _row(r) -> dict[str, Any]:
    out = dict(r)
    for k, v in out.items():
        if hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        elif k in ("team_id", "key_id") and v is not None:
            out[k] = str(v)
        elif k == "cost_inr" and v is not None:
            out[k] = float(v)
    return out


async def list_traces(
    *,
    limit: int = 50,
    team_id: str | None = None,
    session_id: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        f"""
        select {TRACE_LIST_COLUMNS} from traces
        where ($1::uuid is null or team_id = $1::uuid)
          and ($2::text is null or session_id = $2)
          and ($3::text is null or status = $3)
        order by ts desc limit $4
        """,
        team_id,
        session_id,
        status,
        min(max(limit, 1), 500),
    )
    return [_row(r) for r in rows]


async def get_trace(request_id: str) -> dict[str, Any] | None:
    pool = await pg_pool.get()
    row = await pool.fetchrow("select * from traces where request_id = $1", request_id)
    if row is None:
        return None
    out = _row(row)
    for k in ("attempts", "metadata"):
        if isinstance(out.get(k), str):
            out[k] = json.loads(out[k])
    return out
