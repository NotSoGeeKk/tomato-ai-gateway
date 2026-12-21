"""POST /v1/chat/completions: the hot path.

Stages: rate limit (per key) -> validate -> resolve policy (route / alias / team default)
-> build chain -> budget reservation (per team) -> attempt loop (chaos, circuit breaker,
retries, backoff, timeouts; see resilience.py) -> respond -> post-response work: settle
actual usage against the budget, breaker success record, trace (after the last byte).
Guardrails and cache slot into this file in later milestones.

Streaming rule: we pull the FIRST chunk from a provider before sending any bytes to the
client. Until then a failure can fall back to the next provider; after it, a failure
becomes an SSE error event (the client has already received tokens).
"""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from tomato.catalog import ModelSpec
from tomato.config import get_settings
from tomato.errors import all_providers_failed, invalid_request
from tomato.gateway import breaker, limits
from tomato.gateway.auth import Principal
from tomato.gateway.resilience import AllProvidersFailed, run_chain
from tomato.gateway.router import build_chain
from tomato.gateway.routes import ROUTE_HEADER, resolve
from tomato.observability.trace import TraceContext, emit
from tomato.providers import ProviderError, available_models, registry
from tomato.providers.openai_compat import estimated_usage
from tomato.tokens import estimate_prompt_tokens

CHAOS_HEADER = "x-tomato-chaos"


def parse_chaos(header: str | None) -> set[str]:
    """'fail-provider=groq' or 'fail-provider=groq,gemini' (also ';'-separated pairs)."""
    failing: set[str] = set()
    if not header:
        return failing
    for part in header.replace(";", " ").split():
        key, _, value = part.partition("=")
        if key.strip().lower() == "fail-provider":
            failing.update(v.strip().lower() for v in value.split(",") if v.strip())
    return failing


def validate_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise invalid_request("Request body must be a JSON object.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise invalid_request("'messages' must be a non-empty array.", "messages")
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in {
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "function",
        }:
            raise invalid_request(f"messages[{i}] must have a valid 'role'.", f"messages.{i}")
    model = body.get("model", "auto")
    if not isinstance(model, str) or not model:
        raise invalid_request("'model' must be a string.", "model")
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise invalid_request("'tools' must be an array.", "tools")
    return body


def _sse(data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


async def handle_chat(
    request: Request, principal: Principal, ctx: TraceContext
) -> JSONResponse | StreamingResponse:
    """Serve one chat completion. Raises APIError; the caller turns it into a traced error."""
    rate = await limits.check_rate(principal, ctx.request_id)  # 429 if over the key's RPM
    if rate is not None:
        ctx.response_headers.update(rate.headers())
    try:
        raw = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise invalid_request("Request body is not valid JSON.") from None
    body = validate_body(raw)

    s = get_settings()
    stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    chaos = parse_chaos(request.headers.get(CHAOS_HEADER))
    requested = body.get("model", "auto")
    ctx.requested_model = requested
    ctx.stream = stream
    ctx.chaos = sorted(chaos)

    models = available_models()
    resolution = await resolve(requested, request.headers.get(ROUTE_HEADER), principal, models)
    ctx.routing_policy = resolution.policy
    if resolution.route:
        ctx.metadata["route"] = resolution.route
    await breaker.refresh()  # cached; gives "fastest" its live latency numbers
    chain = build_chain(
        requested,
        resolution.policy,
        models,
        needs_tools=bool(body.get("tools")),
        allow=resolution.allow,
        latency=breaker.latency_ms,
    )
    if not chain:
        raise all_providers_failed("No providers are configured for this request.")

    # Budget: reserve an estimate now (429 if the team is out), settle actual usage after.
    prompt_est = estimate_prompt_tokens(body)
    completion_est = int(
        body.get("max_completion_tokens")
        or body.get("max_tokens")
        or s.budget_completion_reserve_tokens
    )
    reservation = await limits.reserve(
        principal,
        ctx.request_id,
        chain[0].cost_inr(prompt_est, completion_est),
        prompt_est + completion_est,
    )
    ctx.after_response.append(
        lambda: limits.settle(
            reservation, ctx.cost_inr, int((ctx.usage or {}).get("total_tokens") or 0)
        )
    )
    providers = registry()

    async def complete(model: ModelSpec) -> dict[str, Any]:
        return await providers[model.provider].complete(body, model)

    async def open_stream(model: ModelSpec):
        upstream = providers[model.provider].stream(body, model)
        try:
            first = await anext(upstream)  # fallback is still possible until this returns
        except StopAsyncIteration:
            raise ProviderError(model.provider, "empty stream", kind="server_error") from None
        except BaseException:
            await upstream.aclose()  # timeout/cancel: don't leak the HTTP stream
            raise
        return first, upstream

    try:
        if not stream:
            model, result, _ = await run_chain(ctx, chain, chaos, complete, s.attempt_timeout_s)
        else:
            model, (first, upstream), _ = await run_chain(
                ctx, chain, chaos, open_stream, s.first_token_timeout_s
            )
    except AllProvidersFailed:
        real = [a for a in ctx.attempts if a["error"] not in ("chaos", "circuit_open")]
        if real and all(a["error"] == "bad_request" for a in real):
            # Every provider that saw the request rejected it: it's the client's request.
            raise invalid_request(
                f"Provider rejected the request: {real[0].get('message', '')}"
            ) from None
        tried = ", ".join(f"{a['model']} ({a['error']})" for a in ctx.attempts)
        raise all_providers_failed(f"All providers failed. Tried: {tried}") from None

    ctx.served_by(model)
    if not stream:
        ctx.record_usage(result.get("usage"), model)
        result["model"] = model.id
        result["usage"] = public_usage(result.get("usage"))
        ctx.mark_first_byte()
        return JSONResponse(result, headers=_headers(ctx), background=BackgroundTask(emit, ctx))

    headers = _headers(ctx)
    headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return StreamingResponse(
        _relay(ctx, first, upstream, model, include_usage, body),
        media_type="text/event-stream",
        headers=headers,
    )


async def _relay(
    ctx: TraceContext,
    first: dict[str, Any],
    upstream: AsyncIterator[dict[str, Any]],
    model: ModelSpec,
    include_usage: bool,
    body: dict[str, Any],
) -> AsyncIterator[bytes]:
    """Forward provider chunks as SSE. A gap longer than STREAM_IDLE_TIMEOUT_S ends the
    stream with an error event. The trace is emitted after [DONE] has been sent, i.e.
    after the hot path ends; on client disconnect it is emitted anyway (shielded)."""
    idle = get_settings().stream_idle_timeout_s
    streamed: list[str] = []  # for a usage estimate if the stream ends before usage arrives
    try:
        try:
            chunk: dict[str, Any] | None = first
            while chunk is not None:
                chunk["model"] = model.id
                if not chunk.get("choices") and "usage" in chunk:
                    ctx.record_usage(chunk["usage"], model)
                    if include_usage:
                        yield _sse({**chunk, "usage": public_usage(chunk["usage"])})
                else:
                    ctx.mark_first_byte()
                    for ch in chunk.get("choices") or ():
                        delta = ch.get("delta") or {}
                        streamed.append(delta.get("content") or "")
                        for tc in delta.get("tool_calls") or ():
                            streamed.append((tc.get("function") or {}).get("arguments") or "")
                    yield _sse(chunk)
                with ctx.provider_timer():
                    try:
                        async with asyncio.timeout(idle):
                            chunk = await anext(upstream, None)
                    except TimeoutError:
                        raise ProviderError(
                            model.provider, f"stream stalled for {idle:.0f}s", kind="timeout"
                        ) from None
        except ProviderError as e:
            ctx.stream_failed(e.message)
            ctx.after_response.append(lambda: breaker.record(model.provider, False))
            yield _sse(
                {
                    "error": {
                        "message": f"Upstream failed mid-stream: {e.message}",
                        "type": "api_error",
                        "code": "upstream_stream_error",
                        "param": None,
                    }
                }
            )
        finally:
            # Also runs if the client disconnects: stop pulling from the provider.
            aclose = getattr(upstream, "aclose", None)
            if aclose is not None:
                await aclose()
        yield _sse("[DONE]")
    except (GeneratorExit, asyncio.CancelledError):
        ctx.metadata["client_disconnected"] = True
        raise
    finally:
        if ctx.usage is None:
            # Client disconnected or the stream broke before the provider sent usage: the
            # provider still bills what it generated, so account an estimate.
            ctx.record_usage(estimated_usage(body, "".join(streamed)), model)
        with anyio.CancelScope(shield=True):
            await emit(ctx)


PUBLIC_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_tokens_details",
    "completion_tokens_details",
)


def public_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Usage as clients see it: standard OpenAI keys only (internal cost/estimate removed)."""
    if not usage:
        return usage
    return {k: usage[k] for k in PUBLIC_USAGE_KEYS if k in usage}


def _headers(ctx: TraceContext) -> dict[str, str]:
    return {
        **ctx.response_headers,
        "X-Request-Id": ctx.request_id,
        "X-Tomato-Model": ctx.model or "",
        "X-Tomato-Provider": ctx.provider or "",
        "X-Tomato-Fallbacks": str(len(ctx.attempts)),
        "X-Tomato-Policy": ctx.routing_policy or "",
        "Server-Timing": ctx.server_timing(),
    }
