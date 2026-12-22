"""Deterministic mock provider for local dev, load tests and chaos tests.

Behaves like a real OpenAI-compatible model: streams token-by-token after a configurable
time-to-first-token, emits tool calls when tools are offered on a user turn, and reports
usage. Latency comes from MOCK_LATENCY_MS (TTFT) and MOCK_TOKEN_DELAY_MS (per chunk).
"""

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from tomato.catalog import ModelSpec, mock_models
from tomato.config import get_settings
from tomato.providers.base import Provider
from tomato.tokens import estimate_prompt_tokens as _prompt_tokens
from tomato.tokens import estimate_tokens
from tomato.tokens import text_of as _text_of


def _fake_args(schema: dict[str, Any], user_text: str) -> dict[str, Any]:
    """Fill required params plausibly: numbers from the text, strings from the text."""
    props = schema.get("properties", {}) or {}
    required = schema.get("required", list(props))
    numbers = re.findall(r"\d+", user_text)
    args: dict[str, Any] = {}
    for name in required:
        typ = (props.get(name) or {}).get("type", "string")
        if typ in ("integer", "number"):
            args[name] = int(numbers[0]) if numbers else 0
        elif typ == "boolean":
            args[name] = False
        elif typ == "array":
            args[name] = []
        elif typ == "object":
            args[name] = {}
        else:
            id_like = re.search(r"\b[A-Z]{2,}-?\d+\b|\b\d{3,}\b", user_text)
            args[name] = id_like.group(0) if id_like and "id" in name.lower() else user_text[:80]
    return args


def _pacing(body: dict[str, Any]) -> tuple[float, float]:
    """(time to first token, per-chunk delay) in seconds. A request may override them with
    "mock": {"ttft_ms": .., "token_delay_ms": ..} (load tests); real providers never see
    this field (only FORWARDED_PARAMS are sent upstream)."""
    s = get_settings()
    over = body.get("mock") if isinstance(body.get("mock"), dict) else {}
    ttft = float(over.get("ttft_ms", s.mock_latency_ms))
    delay = float(over.get("token_delay_ms", s.mock_token_delay_ms))
    return max(ttft, 0) / 1000, max(delay, 0) / 1000


class MockProvider(Provider):
    def __init__(self, name: str = "mock") -> None:
        self.name = name
        self.models = mock_models(name)

    def _plan(self, body: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        """Decide the reply: (text, tool_call)."""
        messages = body.get("messages") or []
        last = messages[-1] if messages else {}
        user_text = _text_of(last.get("content"))
        tools = body.get("tools") or []
        if tools and last.get("role") == "user" and body.get("tool_choice") != "none":
            fn = tools[0].get("function", {})
            args = _fake_args(fn.get("parameters") or {}, user_text)
            call = {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": fn.get("name", "tool"), "arguments": json.dumps(args)},
            }
            return None, call
        fmt = (body.get("response_format") or {}).get("type")
        if fmt in ("json_object", "json_schema"):
            return json.dumps({"answer": f"mock reply to: {user_text[:60]}"}), None
        if last.get("role") == "tool":
            return f"Done. Tool result: {_text_of(last.get('content'))[:120]}", None
        return f"[{self.name}] Mock reply to: {user_text[:200]}", None

    async def complete(self, body: dict[str, Any], model: ModelSpec) -> dict[str, Any]:
        ttft, delay = _pacing(body)
        text, call = self._plan(body)
        out = text if text is not None else call["function"]["arguments"]
        n_chunks = max(1, len(out.split()))
        await asyncio.sleep(ttft + delay * n_chunks)
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if call:
            message["tool_calls"] = [call]
        completion_tokens = estimate_tokens(out)
        prompt_tokens = _prompt_tokens(body)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model.id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if call else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def stream(self, body: dict[str, Any], model: ModelSpec) -> AsyncIterator[dict[str, Any]]:
        ttft, delay = _pacing(body)
        text, call = self._plan(body)
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model.id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        await asyncio.sleep(ttft)
        yield chunk({"role": "assistant", "content": "" if text is not None else None})
        if call:
            fn = call["function"]
            yield chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call["id"],
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": ""},
                        }
                    ]
                }
            )
            pieces = [fn["arguments"][i : i + 16] for i in range(0, len(fn["arguments"]), 16)]
            for piece in pieces:
                await asyncio.sleep(delay)
                yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": piece}}]})
            out = fn["arguments"]
            yield chunk({}, "tool_calls")
        else:
            words = re.findall(r"\S+\s*", text or "")
            for w in words:
                await asyncio.sleep(delay)
                yield chunk({"content": w})
            out = text or ""
            yield chunk({}, "stop")
        prompt_tokens, completion_tokens = _prompt_tokens(body), estimate_tokens(out)
        yield {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model.id,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
