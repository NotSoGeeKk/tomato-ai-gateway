"""POST /v1/chat/completions: the hot path.

Stages: rate limit (per key) -> validate -> guardrails in (PII redaction, blocked topics,
schema check) -> semantic cache lookup (a hit returns here: no provider, no budget) ->
resolve policy (route / alias / team default) -> build chain -> budget reservation (per
team) -> attempt loop (chaos, circuit breaker, retries, backoff, timeouts; see
resilience.py) -> guardrails out (JSON-schema validation + one repair, PII restored for the
client) -> respond -> post-response work: cache store, settle actual usage against the
budget, breaker success record, trace (after the last byte).

Streaming rule: we pull the FIRST chunk from a provider before sending any bytes to the
client. Until then a failure can fall back to the next provider; after it, a failure
becomes an SSE error event (the client has already received tokens).
"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import anyio
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from tomato.cache import semantic as semantic_cache
from tomato.catalog import ModelSpec
from tomato.config import get_settings
from tomato.errors import (
    all_providers_failed,
    content_blocked,
    invalid_request,
    schema_failed,
)
from tomato.gateway import breaker, limits
from tomato.gateway.auth import Principal
from tomato.gateway.resilience import AllProvidersFailed, run_chain
from tomato.gateway.router import build_chain
from tomato.gateway.routes import ROUTE_HEADER, resolve
from tomato.guardrails import pii, schema, topics
from tomato.observability.trace import TraceContext, emit
from tomato.prompts import registry as prompt_registry
from tomato.providers import ProviderError, available_models, registry
from tomato.providers.openai_compat import estimated_usage
from tomato.shadow import shadow
from tomato.tokens import estimate_prompt_tokens

CHAOS_HEADER = "x-tomato-chaos"
FALLBACK_HEADER = "x-tomato-fallback"  # "off": a pinned model is the only candidate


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
    if isinstance(raw, dict) and raw.get("prompt") is not None:
        raw = await _apply_prompt(raw, principal, ctx)  # render a registry prompt
    body = validate_body(raw)

    s = get_settings()
    stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    chaos = parse_chaos(request.headers.get(CHAOS_HEADER))
    requested = body.get("model", "auto")
    ctx.requested_model = requested
    ctx.stream = stream
    ctx.chaos = sorted(chaos)

    # Guardrails, input side. Everything after this point only sees the redacted body.
    redactor = pii.Redactor()
    if s.pii_redaction_enabled:
        body = pii.redact_body(body, redactor)
        if redactor.counts:
            ctx.metadata["pii_redacted"] = dict(redactor.counts)
            body = pii.add_placeholder_note(body)
    ctx.metadata["request_preview"] = _preview(topics.latest_user_text(body))
    verdict = await topics.check(body, principal.blocked_topics, ctx.metadata)
    if verdict is not None:
        ctx.metadata["blocked_topic"] = {"topic": verdict.topic, "via": verdict.via}
        raise content_blocked(verdict.topic)
    schema_req = schema.requested(body)  # 400 on an invalid schema
    stream_out = stream
    if schema_req is not None and stream:
        stream = False  # must see the whole reply to validate it; re-streamed below
    restore = s.pii_restore_responses and redactor.active

    # Semantic cache (on the redacted request). A hit is answered here.
    cache_plan = semantic_cache.plan(
        body,
        principal,
        request.headers.get(semantic_cache.CACHE_HEADER),
        request.headers.get(ROUTE_HEADER),
        chaos=bool(chaos),
    )
    hit = await semantic_cache.lookup(cache_plan, principal)
    ctx.provider_wait += cache_plan.info.get("embed_ms", 0) / 1000  # upstream API time
    ctx.metadata["cache"] = cache_plan.info
    ctx.response_headers["X-Tomato-Cache"] = cache_plan.info.get("result", cache_plan.reason)
    if hit is not None:
        return await _cache_response(
            ctx, principal, hit, redactor if restore else None, stream_out, include_usage
        )

    models = available_models(pinned=requested)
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
    if request.headers.get(FALLBACK_HEADER, "").lower() == "off" and resolution.source in (
        "pinned_model",
    ):
        chain = chain[:1]  # exactly the requested model (e.g. eval comparisons)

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
    ctx.defer(
        "budget_settle",
        lambda: limits.settle(
            reservation, ctx.cost_inr, int((ctx.usage or {}).get("total_tokens") or 0)
        ),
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
        if schema_req is not None:
            result = await _enforce_schema(ctx, body, result, model, schema_req)
        ctx.metadata["response_preview"] = _preview(_reply_text(result))  # still redacted
        first_choice = result["choices"][0]
        redacted_msg = json.loads(json.dumps(first_choice["message"]))  # before PII restore
        ctx.defer(
            "cache_store",
            lambda: semantic_cache.store(
                cache_plan,
                principal,
                redacted_msg,
                first_choice.get("finish_reason"),
                model.id,
                ctx.usage,
                ctx.cost_inr,
            ),
        )
        _defer_shadow(
            ctx,
            principal,
            body,
            model,
            redacted_msg.get("content"),
            [
                {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                for tc in redacted_msg.get("tool_calls") or []
            ],
            bool(chaos),
        )
        if restore:
            pii.restore_completion(result, redactor)
        result["model"] = model.id
        result["usage"] = public_usage(ctx.usage)
        ctx.response_headers["X-Tomato-Cost-Inr"] = f"{ctx.cost_inr:.6f}"
        ctx.mark_first_byte()
        if stream_out:
            headers = _headers(ctx)
            headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            return StreamingResponse(
                _completion_as_sse(ctx, result, include_usage),
                media_type="text/event-stream",
                headers=headers,
            )
        return JSONResponse(result, headers=_headers(ctx), background=BackgroundTask(emit, ctx))

    headers = _headers(ctx)
    headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    restorer = pii.ChunkRestorer(redactor) if restore else None

    def store_streamed(text: str, finish: str | None, tool_calls: bool) -> None:
        message = {"role": "assistant", "content": text, "tool_calls": tool_calls or None}
        ctx.defer(
            "cache_store",
            lambda: semantic_cache.store(
                cache_plan, principal, message, finish, model.id, ctx.usage, ctx.cost_inr
            ),
        )
        if not tool_calls:  # streamed tool-call arguments arrive in fragments: not compared
            _defer_shadow(ctx, principal, body, model, text, [], bool(chaos))

    return StreamingResponse(
        _relay(ctx, first, upstream, model, include_usage, body, restorer, store_streamed),
        media_type="text/event-stream",
        headers=headers,
    )


def _defer_shadow(
    ctx: TraceContext,
    principal: Principal,
    body: dict[str, Any],
    model: ModelSpec,
    content: str | None,
    tool_calls: list[dict],
    chaos: bool,
) -> None:
    """After the response: maybe replay this (redacted) request against a candidate."""
    ctx.defer(
        "shadow_enqueue",
        lambda: shadow.maybe_enqueue(
            team_id=principal.team_id,
            request_id=ctx.request_id,
            body=body,
            served=model,
            content=content,
            tool_calls=tool_calls,
            latency_ms=ctx.provider_wait * 1000,
            cost_inr=ctx.cost_inr,
            tokens=(ctx.usage or {}).get("total_tokens"),
            session=ctx.session_id,
            chaos=chaos,
            prompt_preview=ctx.metadata.get("request_preview", ""),
        ),
    )


async def _cache_response(
    ctx: TraceContext,
    principal: Principal,
    hit: semantic_cache.Hit,
    redactor: pii.Redactor | None,
    stream_out: bool,
    include_usage: bool,
) -> JSONResponse | StreamingResponse:
    """Serve a cached answer. No provider is called. The team is charged
    CACHE_HIT_CHARGE_FRACTION of the original cost (and the hit passes the budget check like
    any request); the provider spend avoided is recorded as saved_inr."""
    s = get_settings()
    original_cost = float(hit.usage.get("cost_inr") or 0.0)
    usage = {
        k: int(hit.usage.get(k) or 0)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    charge = original_cost * s.cache_hit_charge_fraction
    if s.cache_hit_charge_fraction <= 0:
        usage = {k: 0 for k in usage}
    reservation = await limits.reserve(principal, ctx.request_id, charge, usage["total_tokens"])
    ctx.defer("budget_settle", lambda: limits.settle(reservation, charge, usage["total_tokens"]))

    message = json.loads(json.dumps(hit.response["message"]))
    result = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": hit.model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop", "logprobs": None}],
        "usage": dict(usage),
    }
    ctx.cache_hit = True
    ctx.model, ctx.provider = hit.model, "cache"
    ctx.usage, ctx.cost_inr = dict(usage), charge
    ctx.metadata["cache"]["saved_inr"] = round(original_cost, 6)
    ctx.metadata["response_preview"] = _preview(message.get("content"))
    ctx.defer("cache_hit_count", lambda: semantic_cache.record_hit(hit.entry_id))
    if redactor is not None:
        pii.restore_completion(result, redactor)
    ctx.mark_first_byte()
    headers = _headers(ctx)
    headers["X-Tomato-Cache-Similarity"] = f"{hit.similarity:.4f}"
    if stream_out:
        headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return StreamingResponse(
            _completion_as_sse(ctx, result, include_usage),
            media_type="text/event-stream",
            headers=headers,
        )
    return JSONResponse(result, headers=headers, background=BackgroundTask(emit, ctx))


async def _enforce_schema(
    ctx: TraceContext,
    body: dict[str, Any],
    result: dict[str, Any],
    model: ModelSpec,
    req: schema.SchemaRequest,
) -> dict[str, Any]:
    """Validate the reply against the requested schema; one repair call if it fails."""
    s = get_settings()
    msg = result["choices"][0]["message"]
    if msg.get("tool_calls"):
        ctx.metadata["schema"] = {"skipped": "tool_calls"}
        return result
    clean, errors = schema.check_reply(msg.get("content"), req)
    if clean is not None:
        msg["content"] = clean
        ctx.metadata["schema"] = {"valid": True, "repaired": False}
        return result
    ctx.metadata["schema"] = {"valid": False, "first_errors": errors[:3]}
    if not s.json_repair_enabled:
        raise schema_failed(errors)
    try:
        with ctx.provider_timer():
            async with asyncio.timeout(s.attempt_timeout_s):
                fixed = await registry()[model.provider].complete(
                    schema.repair_body(body, msg.get("content"), errors, req), model
                )
    except (ProviderError, TimeoutError) as e:
        ctx.metadata["schema"]["repair_error"] = type(e).__name__
        raise schema_failed(errors) from None
    ctx.add_usage(fixed.get("usage"), model)
    clean, repair_errors = schema.check_reply(fixed["choices"][0]["message"].get("content"), req)
    if clean is None:
        ctx.metadata["schema"]["repair_errors"] = repair_errors[:3]
        raise schema_failed(repair_errors)
    msg["content"] = clean
    result["choices"][0]["finish_reason"] = "stop"
    ctx.metadata["schema"] = {"valid": True, "repaired": True, "first_errors": errors[:3]}
    return result


async def _apply_prompt(raw: dict[str, Any], principal: Principal, ctx: TraceContext) -> dict:
    """Render a registry prompt into the request.

    "prompt": "name" | {"id": "name", "version": 2 | "label": "staging", "variables": {...}}
    Template messages come first, then any request messages. Version params (temperature,
    max_tokens, response_format, ...) are defaults the request can override; the version's
    model applies when the request asks for "auto" or names no model.
    """
    spec = raw["prompt"]
    if isinstance(spec, str):
        spec = {"id": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("id"), str):
        raise invalid_request("'prompt' must be a name or {\"id\": name, ...}.", "prompt")
    version, label = spec.get("version"), spec.get("label")
    if version is not None and (not isinstance(version, int) or version < 1):
        raise invalid_request("'prompt.version' must be a positive integer.", "prompt.version")
    variables = spec.get("variables") or {}
    if not isinstance(variables, dict):
        raise invalid_request("'prompt.variables' must be an object.", "prompt.variables")
    pv = await prompt_registry.resolve(principal.team_id, spec["id"], version=version, label=label)
    body = {k: v for k, v in raw.items() if k != "prompt"}
    extra = raw.get("messages") or []
    if not isinstance(extra, list):
        raise invalid_request("'messages' must be an array.", "messages")
    body["messages"] = prompt_registry.render(pv, variables) + extra
    for k, v in pv.params.items():
        body.setdefault(k, v)
    if pv.model and body.get("model", "auto") in ("auto", "", None):
        body["model"] = pv.model
    ctx.metadata["prompt"] = {
        "name": pv.name,
        "version": pv.version,
        "label": None if version is not None else (label or prompt_registry.DEFAULT_LABEL),
    }
    ctx.response_headers["X-Tomato-Prompt"] = f"{pv.name}@v{pv.version}"
    return body


async def _completion_as_sse(
    ctx: TraceContext, result: dict[str, Any], include_usage: bool
) -> AsyncIterator[bytes]:
    """Stream an already-complete (validated) reply in OpenAI chunk format."""
    base = {
        "id": result["id"],
        "object": "chat.completion.chunk",
        "created": result["created"],
        "model": result["model"],
    }
    try:
        for ch in result["choices"]:
            i, msg = ch["index"], ch["message"]
            yield _sse(
                {
                    **base,
                    "choices": [
                        {
                            "index": i,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            if msg.get("content"):
                yield _sse(
                    {
                        **base,
                        "choices": [
                            {
                                "index": i,
                                "delta": {"content": msg["content"]},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            for k, tc in enumerate(msg.get("tool_calls") or []):
                yield _sse(
                    {
                        **base,
                        "choices": [
                            {
                                "index": i,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": k,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": tc["function"],
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            yield _sse(
                {
                    **base,
                    "choices": [
                        {"index": i, "delta": {}, "finish_reason": ch.get("finish_reason")}
                    ],
                }
            )
        if include_usage:
            yield _sse({**base, "choices": [], "usage": result.get("usage")})
        yield _sse("[DONE]")
    finally:
        with anyio.CancelScope(shield=True):
            await emit(ctx)


def _preview(text: str | None, limit: int = 300) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _reply_text(result: dict[str, Any]) -> str:
    msg = (result.get("choices") or [{}])[0].get("message") or {}
    if msg.get("content"):
        return msg["content"]
    calls = msg.get("tool_calls") or []
    return " ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in calls)


async def _relay(
    ctx: TraceContext,
    first: dict[str, Any],
    upstream: AsyncIterator[dict[str, Any]],
    model: ModelSpec,
    include_usage: bool,
    body: dict[str, Any],
    restorer: pii.ChunkRestorer | None = None,
    on_complete=None,
) -> AsyncIterator[bytes]:
    """Forward provider chunks as SSE. A gap longer than STREAM_IDLE_TIMEOUT_S ends the
    stream with an error event. The trace is emitted after [DONE] has been sent, i.e.
    after the hot path ends; on client disconnect it is emitted anyway (shielded)."""
    idle = get_settings().stream_idle_timeout_s
    streamed: list[str] = []  # for a usage estimate if the stream ends before usage arrives
    content: list[str] = []  # redacted reply text, for the cache
    finish: str | None = None
    saw_tool_calls = False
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
                        content.append(delta.get("content") or "")
                        finish = ch.get("finish_reason") or finish
                        for tc in delta.get("tool_calls") or ():
                            saw_tool_calls = True
                            streamed.append((tc.get("function") or {}).get("arguments") or "")
                    if restorer is not None:  # client gets real values back; we keep redacted
                        chunk = restorer.process(chunk)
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
            ctx.defer("breaker_record", lambda: breaker.record(model.provider, False))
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
        if on_complete is not None and ctx.status == "ok":
            on_complete("".join(content), finish, saw_tool_calls)
    except (GeneratorExit, asyncio.CancelledError):
        ctx.metadata["client_disconnected"] = True
        raise
    finally:
        ctx.metadata["response_preview"] = _preview("".join(streamed))  # redacted text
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
