"""The attempt loop: chain order, chaos, circuit breaker, retries, backoff and timeouts.

For each model in the chain (one per provider, ordered by policy):
  1. chaos header names the provider    -> counted as a failure, next provider
  2. breaker open (or half-open, full)  -> skipped without a call, next provider
  3. call it, bounded by the attempt timeout and the request deadline:
       success                          -> done (success recorded after the response)
       5xx / timeout / connection error -> retry the same provider once, with
                                           exponential backoff + jitter
       429                              -> next provider at once (a rate limit won't
                                           clear in ms); retried only if it's the last
                                           candidate and Retry-After is short
       401/403/404                      -> next provider (our config is broken there)
       400                              -> next provider (may be a provider quirk)
     every failure but 400 is reported to the breaker; once it opens we stop retrying.
  4. If everything failed and some providers were skipped only because their breaker is
     open, try those as a last resort: a breaker must never be the sole reason for a 503.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

from tomato.catalog import ModelSpec
from tomato.config import get_settings
from tomato.gateway import breaker
from tomato.observability.trace import TraceContext
from tomato.providers.base import ProviderError


class AllProvidersFailed(Exception):
    pass


Invoke = Callable[[ModelSpec], Awaitable[Any]]


def backoff_delay(attempt_no: int, retry_after: float | None) -> float | None:
    """Delay before retry number attempt_no+1, or None to move on instead of waiting."""
    s = get_settings()
    cap = s.retry_backoff_max_ms / 1000
    delay = min(cap, s.retry_backoff_base_ms / 1000 * (2**attempt_no)) * random.uniform(0.5, 1.5)
    if retry_after is not None:
        if retry_after > cap:
            return None  # provider asked for a longer pause than we're willing to hold
        delay = max(delay, retry_after)
    return min(delay, cap)


def _attempt_entry(model: ModelSpec, err: ProviderError, try_no: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"model": model.id, "error": err.kind, "try": try_no}
    if err.status:
        entry["status"] = err.status
    if err.message:
        entry["message"] = err.message[:200]
    return entry


async def _try_provider(
    ctx: TraceContext,
    model: ModelSpec,
    admission: breaker.Admission,
    invoke: Invoke,
    timeout_s: float,
    deadline: float,
    is_last: bool,
) -> tuple[Any, float] | None:
    s = get_settings()
    probe = admission.probe
    for try_no in range(1, s.retry_attempts_per_provider + 1):
        remaining = deadline - time.perf_counter()
        if remaining <= 0.05:
            ctx.attempts.append({"model": model.id, "error": "deadline", "try": try_no})
            return None
        started = time.perf_counter()
        try:
            with ctx.provider_timer():
                async with asyncio.timeout(min(timeout_s, remaining)):
                    result = await invoke(model)
            latency_ms = (time.perf_counter() - started) * 1000
            ctx.defer(
                "breaker_record",
                lambda p=probe, ms=latency_ms: breaker.record(
                    model.provider, True, probe=p, model_id=model.id, latency_ms=ms
                ),
            )
            return result, latency_ms
        except TimeoutError:
            err = ProviderError(
                model.provider,
                f"no response within {min(timeout_s, remaining):.1f}s",
                kind="timeout",
            )
        except ProviderError as e:
            err = e
        ctx.attempts.append(_attempt_entry(model, err, try_no))

        state = None
        if err.counts_against_provider:
            state = await breaker.record(model.provider, False, probe=probe)
            probe = False  # the probe slot is released by the record
        if state == "open" or not err.retryable or try_no >= s.retry_attempts_per_provider:
            return None
        if err.kind == "rate_limited" and not (is_last and err.retry_after is not None):
            return None
        delay = backoff_delay(try_no - 1, err.retry_after)
        if delay is None or time.perf_counter() + delay >= deadline:
            return None
        await asyncio.sleep(delay)
    return None


async def run_chain(
    ctx: TraceContext,
    chain: list[ModelSpec],
    chaos: set[str],
    invoke: Invoke,
    timeout_s: float,
) -> tuple[ModelSpec, Any, float]:
    """Return (model that served, invoke() result, provider latency ms of that attempt)."""
    s = get_settings()
    deadline = ctx.started + s.request_deadline_s
    skipped_open: list[ModelSpec] = []
    for i, model in enumerate(chain):
        is_last = i == len(chain) - 1
        if model.provider in chaos:
            ctx.attempts.append({"model": model.id, "error": "chaos"})
            if s.chaos_feeds_breaker:
                await breaker.record(model.provider, False)
            continue
        admission = await breaker.admit(model.provider)
        if not admission.allowed:
            ctx.attempts.append(
                {"model": model.id, "error": "circuit_open", "breaker": admission.state}
            )
            skipped_open.append(model)
            continue
        if admission.probe:
            ctx.metadata.setdefault("probes", []).append(model.provider)
        out = await _try_provider(ctx, model, admission, invoke, timeout_s, deadline, is_last)
        if out is not None:
            return model, out[0], out[1]

    # Last resort: providers skipped only because their breaker is open.
    for model in skipped_open:
        if time.perf_counter() >= deadline:
            break
        ctx.metadata["breaker_bypassed"] = True
        out = await _try_provider(
            ctx, model, breaker.Admission(True), invoke, timeout_s, deadline, True
        )
        if out is not None:
            return model, out[0], out[1]
    raise AllProvidersFailed()
