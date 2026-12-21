"""POST /v1/chat/completions: the hot path.

Current stages: validate -> build chain -> try providers in order (chaos header skips a
provider) -> respond -> emit trace (after the last byte). Rate limits, budgets, guardrails,
cache and retries/breaker slot into this file in later milestones.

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

from tomato.errors import all_providers_failed, invalid_request
from tomato.gateway.auth import Principal
from tomato.gateway.router import build_chain
from tomato.observability.trace import TraceContext, emit
from tomato.providers import ProviderError, available_models, registry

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
    try:
        raw = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise invalid_request("Request body is not valid JSON.") from None
    body = validate_body(raw)

    stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    chaos = parse_chaos(request.headers.get(CHAOS_HEADER))
    ctx.requested_model = body.get("model", "auto")
    ctx.stream = stream
    ctx.chaos = sorted(chaos)

    chain = build_chain(
        body.get("model", "auto"),
        principal.routing_policy,
        available_models(),
        needs_tools=bool(body.get("tools")),
    )
    if not chain:
        raise all_providers_failed("No providers are configured for this request.")

    providers = registry()
    attempts = ctx.attempts

    for model in chain:
        if model.provider in chaos:
            attempts.append({"model": model.id, "error": "chaos"})
            continue
        provider = providers[model.provider]
        try:
            if not stream:
                with ctx.provider_timer():
                    result = await provider.complete(body, model)
                ctx.served_by(model)
                ctx.record_usage(result.get("usage"), model)
                result["model"] = model.id
                result["usage"] = public_usage(result.get("usage"))
                ctx.mark_first_byte()
                return JSONResponse(
                    result, headers=_headers(ctx), background=BackgroundTask(emit, ctx)
                )

            upstream = provider.stream(body, model)
            with ctx.provider_timer():
                first = await anext(upstream)  # fallback is still possible until this returns
        except ProviderError as e:
            # Always try the next provider: see ProviderError for why even 4xx falls back.
            attempts.append(
                {"model": model.id, "error": e.kind, "status": e.status, "message": e.message}
            )
            continue
        except StopAsyncIteration:
            attempts.append({"model": model.id, "error": "empty_stream"})
            continue

        ctx.served_by(model)
        headers = _headers(ctx)
        headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return StreamingResponse(
            _relay(ctx, first, upstream, model, include_usage),
            media_type="text/event-stream",
            headers=headers,
        )

    real = [a for a in attempts if a["error"] != "chaos"]
    if real and all(a["error"] == "bad_request" for a in real):
        # Every provider that saw the request rejected it: it's the client's request.
        raise invalid_request(f"Provider rejected the request: {real[0]['message']}")
    tried = ", ".join(f"{a['model']} ({a['error']})" for a in attempts)
    raise all_providers_failed(f"All providers failed. Tried: {tried}")


async def _relay(
    ctx: TraceContext,
    first: dict[str, Any],
    upstream: AsyncIterator[dict[str, Any]],
    model,
    include_usage: bool,
) -> AsyncIterator[bytes]:
    """Forward provider chunks as SSE. The trace is emitted after [DONE] has been sent,
    i.e. after the hot path ends; on client disconnect it is emitted anyway (shielded)."""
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
                    yield _sse(chunk)
                with ctx.provider_timer():
                    chunk = await anext(upstream, None)
        except ProviderError as e:
            ctx.stream_failed(e.message)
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
        "X-Request-Id": ctx.request_id,
        "X-Tomato-Model": ctx.model or "",
        "X-Tomato-Provider": ctx.provider or "",
        "X-Tomato-Fallbacks": str(len(ctx.attempts)),
        "Server-Timing": ctx.server_timing(),
    }
