"""Trace drain: Redis Stream -> Postgres. Runs in the worker, never in the gateway.

Delivery is at-least-once (consumer group + ack after insert) and inserts are idempotent
(request_id primary key, ON CONFLICT DO NOTHING), so traces land exactly once.

- Entries a crashed drain left un-acked are reclaimed after RECLAIM_IDLE_MS.
- Unparseable entries are acked and counted ("bad") so one poison message can't block.
- Acked entries are XDEL'd: the stream length is the real backlog.
- Safe to run concurrently (each run is its own consumer).
"""

import json
import logging
import time
import uuid
from typing import Any

from redis.exceptions import ResponseError

from tomato.config import get_settings
from tomato.resources import pg_pool, redis_client

log = logging.getLogger("tomato.drain")

GROUP = "trace-writers"
RECLAIM_IDLE_MS = 60_000

# One statement per batch: JSON array -> typed rows -> insert, returning what was new.
INSERT_SQL = """
insert into traces (
    request_id, ts, team_id, key_id, endpoint, requested_model, routing_policy, model,
    provider, stream, status, http_status, error_type, error_message, fallback_count,
    attempts, chaos, cache_hit, prompt_tokens, completion_tokens, total_tokens,
    usage_estimated, cost_inr, latency_ms, ttft_ms, provider_ms, overhead_ms, session_id,
    metadata
)
select
    r.request_id, to_timestamp(r.ts), r.team_id, r.key_id, r.endpoint, r.requested_model,
    r.routing_policy, r.model, r.provider, coalesce(r.stream, false), r.status,
    r.http_status, r.error_type, r.error_message, coalesce(r.fallback_count, 0),
    coalesce(r.attempts, '[]'), coalesce(r.chaos, '{}'), coalesce(r.cache_hit, false),
    r.prompt_tokens, r.completion_tokens, r.total_tokens,
    coalesce(r.usage_estimated, false), coalesce(r.cost_inr, 0), r.latency_ms, r.ttft_ms,
    r.provider_ms, r.overhead_ms, r.session_id, coalesce(r.metadata, '{}')
from jsonb_to_recordset($1::jsonb) as r(
    request_id text, ts double precision, team_id uuid, key_id uuid, endpoint text,
    requested_model text, routing_policy text, model text, provider text, stream boolean,
    status text, http_status integer, error_type text, error_message text,
    fallback_count integer, attempts jsonb, chaos text[], cache_hit boolean,
    prompt_tokens integer, completion_tokens integer, total_tokens integer,
    usage_estimated boolean, cost_inr numeric, latency_ms real, ttft_ms real,
    provider_ms real, overhead_ms real, session_id text, metadata jsonb
)
on conflict (request_id) do nothing
returning request_id
"""

REQUIRED = ("request_id", "ts", "endpoint", "status", "http_status")


async def ensure_group() -> None:
    redis = await redis_client.get()
    try:
        await redis.xgroup_create(get_settings().trace_stream, GROUP, id="0", mkstream=True)
    except ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


async def _write(messages: list[tuple[str, dict[str, str]]], stats: dict[str, int]) -> None:
    if not messages:
        return
    records: list[dict[str, Any]] = []
    for _id, fields in messages:
        try:
            rec = json.loads(fields["t"])
            if not all(rec.get(k) is not None for k in REQUIRED):
                raise ValueError("missing required field")
            records.append(rec)
        except (KeyError, ValueError, TypeError):
            stats["bad"] += 1
    if records:
        pool = await pg_pool.get()
        rows = await pool.fetch(INSERT_SQL, json.dumps(records, default=str))
        stats["inserted"] += len(rows)
        stats["duplicates"] += len(records) - len(rows)
    ids = [m[0] for m in messages]
    redis = await redis_client.get()
    stream = get_settings().trace_stream
    async with redis.pipeline(transaction=False) as pipe:
        pipe.xack(stream, GROUP, *ids)
        pipe.xdel(stream, *ids)
        await pipe.execute()
    stats["batches"] += 1


async def drain(max_seconds: float = 20.0, batch: int = 500) -> dict[str, Any]:
    """Drain until the stream is empty or the time budget is used. Returns counters."""
    started = time.monotonic()
    stream = get_settings().trace_stream
    consumer = f"drain-{uuid.uuid4().hex[:10]}"
    stats: dict[str, Any] = {"inserted": 0, "duplicates": 0, "bad": 0, "batches": 0, "reclaimed": 0}
    await ensure_group()
    redis = await redis_client.get()
    try:
        # 1. Entries a crashed drain read but never acked.
        claimed = await redis.xautoclaim(
            stream, GROUP, consumer, min_idle_time=RECLAIM_IDLE_MS, start_id="0-0", count=batch
        )
        stale = claimed[1] if claimed else []
        stats["reclaimed"] = len(stale)
        await _write(stale, stats)

        # 2. New entries.
        while time.monotonic() - started < max_seconds:
            resp = await redis.xreadgroup(GROUP, consumer, {stream: ">"}, count=batch)
            if not resp or not resp[0][1]:
                break
            await _write(resp[0][1], stats)
    finally:
        # Our pending list is empty unless a write failed; only then keep the consumer so
        # its entries stay pending and get reclaimed by a later run.
        try:
            pending = await redis.xpending_range(stream, GROUP, "-", "+", 1, consumer)
            if not pending:
                await redis.xgroup_delconsumer(stream, GROUP, consumer)
        except Exception:  # noqa: BLE001
            pass
    stats["seconds"] = round(time.monotonic() - started, 3)
    if stats["inserted"] or stats["bad"]:
        log.info("trace drain: %s", stats)
    return stats


async def queue_stats() -> dict[str, Any]:
    from tomato.observability import trace

    await ensure_group()
    redis = await redis_client.get()
    stream = get_settings().trace_stream
    info = await redis.xpending(stream, GROUP)
    return {
        "backlog": await redis.xlen(stream),
        "pending": info.get("pending", 0) if isinstance(info, dict) else 0,
        "dropped_this_instance": trace.dropped_traces,
    }
