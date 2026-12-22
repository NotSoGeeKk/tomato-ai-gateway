"""Per-request trace: collected on the hot path, emitted after the response is sent.

The gateway never writes traces to the database. It does one Redis XADD after the last
byte reaches the client (Starlette background task, or the end of the SSE generator),
bounded by TRACE_EMIT_TIMEOUT_MS. If Redis is slow or down the trace is dropped and
counted; the request is unaffected. The drain (worker) moves the stream into Postgres.
"""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from tomato.catalog import ModelSpec
from tomato.config import get_settings
from tomato.errors import APIError
from tomato.resources import redis_client

log = logging.getLogger("tomato.trace")

SESSION_HEADER = "x-tomato-session"

# Counted per process; exposed on /internal/traces/stats and in logs.
dropped_traces = 0


def request_start(request: Request) -> float:
    """perf_counter() at the moment the request entered the app (set by TimingMiddleware)."""
    return getattr(request.state, "t_start", None) or time.perf_counter()


@dataclass
class TraceContext:
    request_id: str
    started: float  # perf_counter at request entry
    ts: float  # wall clock (epoch seconds) at request entry
    endpoint: str
    team_id: str | None = None
    key_id: str | None = None
    requested_model: str | None = None
    routing_policy: str | None = None
    stream: bool = False
    chaos: list[str] = field(default_factory=list)
    session_id: str | None = None
    # outcome
    model: str | None = None
    provider: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    http_status: int = 200
    error_type: str | None = None
    error_message: str | None = None
    cache_hit: bool = False
    usage: dict[str, Any] | None = None
    cost_inr: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    # extra headers for the response (rate-limit info)
    response_headers: dict[str, str] = field(default_factory=dict)
    # work deferred until the response is sent: (name, coroutine factory). See defer().
    after_response: list[tuple[str, Callable[[], Awaitable[Any]]]] = field(default_factory=list)
    # timing
    provider_wait: float = 0.0
    first_byte_at: float | None = None
    finished_at: float | None = None

    @classmethod
    def start(cls, request: Request, request_id: str, endpoint: str) -> "TraceContext":
        started = request_start(request)
        ts = time.time() - (time.perf_counter() - started)
        session = request.headers.get(SESSION_HEADER)
        return cls(
            request_id=request_id,
            started=started,
            ts=ts,
            endpoint=endpoint,
            session_id=session[:200] if session else None,
        )

    def defer(self, name: str, fn: Callable[[], Awaitable[Any]]) -> None:
        """Run fn after the response is sent (budget settle, breaker record, cache store...)."""
        self.after_response.append((name, fn))

    @contextmanager
    def provider_timer(self) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.provider_wait += time.perf_counter() - t

    def mark_first_byte(self) -> None:
        if self.first_byte_at is None:
            self.first_byte_at = time.perf_counter()

    def served_by(self, model: ModelSpec) -> None:
        self.model, self.provider = model.id, model.provider

    def record_usage(self, usage: dict[str, Any] | None, model: ModelSpec) -> None:
        if not usage:
            return
        self.usage = usage
        if isinstance(usage.get("cost_usd"), int | float):  # provider-reported real cost
            self.cost_inr = usage["cost_usd"] * get_settings().usd_inr
        else:
            self.cost_inr = model.cost_inr(
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            )

    def add_usage(self, usage: dict[str, Any] | None, model: ModelSpec) -> None:
        """Accumulate usage from an additional provider call (e.g. a JSON repair)."""
        if not usage:
            return
        if self.usage is None:
            self.record_usage(usage, model)
            return
        merged = {
            k: (self.usage.get(k) or 0) + (usage.get(k) or 0)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        merged["estimated"] = bool(self.usage.get("estimated") or usage.get("estimated"))
        previous = self.cost_inr
        self.record_usage(usage, model)
        self.cost_inr += previous
        self.usage = merged

    def fail(self, err: APIError) -> None:
        from tomato.guardrails.pii import redact_text  # provider errors can echo input

        self.status = "error"
        self.http_status = err.status
        self.error_type = err.code or err.type
        self.error_message = redact_text(err.message[:500])

    def stream_failed(self, message: str) -> None:
        from tomato.guardrails.pii import redact_text

        self.status = "stream_error"
        self.error_type = "upstream_stream_error"
        self.error_message = redact_text(message[:500])

    def finish(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.perf_counter()

    # --- derived timings (ms) ------------------------------------------------------

    def elapsed_ms(self) -> float:
        end = self.finished_at or time.perf_counter()
        return (end - self.started) * 1000

    def server_timing(self) -> str:
        """Server-Timing header value: gateway overhead vs provider time so far."""
        total = (time.perf_counter() - self.started) * 1000
        provider = self.provider_wait * 1000
        return f"gateway;dur={max(total - provider, 0):.1f}, provider;dur={provider:.1f}"

    def to_record(self) -> dict[str, Any]:
        latency = self.elapsed_ms()
        provider_ms = self.provider_wait * 1000
        usage = self.usage or {}
        return {
            "request_id": self.request_id,
            "ts": self.ts,
            "team_id": self.team_id,
            "key_id": self.key_id,
            "endpoint": self.endpoint,
            "requested_model": self.requested_model,
            "routing_policy": self.routing_policy,
            "model": self.model,
            "provider": self.provider,
            "stream": self.stream,
            "status": self.status,
            "http_status": self.http_status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "fallback_count": len(self.attempts),
            "attempts": self.attempts,
            "chaos": self.chaos,
            "cache_hit": self.cache_hit,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "usage_estimated": bool(usage.get("estimated")),
            "cost_inr": round(self.cost_inr, 6),
            "latency_ms": round(latency, 2),
            "ttft_ms": round((self.first_byte_at - self.started) * 1000, 2)
            if self.first_byte_at
            else None,
            "provider_ms": round(provider_ms, 2),
            "overhead_ms": round(max(latency - provider_ms, 0.0), 2),
            "session_id": self.session_id,
            "metadata": self.metadata,
        }


async def emit(ctx: TraceContext) -> bool:
    """Post-response work: run deferred hooks, then queue the trace.
    Never raises; each step is time-boxed (hooks by their own timeouts, the trace by
    TRACE_EMIT_TIMEOUT_MS)."""
    global dropped_traces
    ctx.finish()
    # The hooks are independent (budget settle, breaker record, cache store, hit counter),
    # so they run concurrently: one slow call can't delay the others. Their durations go
    # into the trace (post_response_ms), which shows what happens after the hot path.
    timings: dict[str, float] = {}

    async def run(name: str, fn: Callable[[], Awaitable[Any]]) -> None:
        started = time.perf_counter()
        try:
            await fn()
        except Exception as e:  # noqa: BLE001
            log.warning("post-response %s failed (%s): %s", name, ctx.request_id, type(e).__name__)
        finally:
            timings[name] = round((time.perf_counter() - started) * 1000, 1)

    if ctx.after_response:
        await asyncio.gather(*(run(name, fn) for name, fn in ctx.after_response))
        ctx.metadata["post_response_ms"] = timings
    s = get_settings()
    try:
        record = json.dumps(ctx.to_record(), separators=(",", ":"), default=str)
        redis = await redis_client.get()
        await asyncio.wait_for(
            redis.xadd(
                s.trace_stream,
                {"t": record},
                maxlen=s.trace_stream_maxlen,
                approximate=True,
            ),
            timeout=s.trace_emit_timeout_ms / 1000,
        )
        return True
    except Exception as e:  # noqa: BLE001 - tracing must never break a request
        dropped_traces += 1
        log.warning(
            "trace dropped (%s): %s total=%d", ctx.request_id, type(e).__name__, dropped_traces
        )
        return False
