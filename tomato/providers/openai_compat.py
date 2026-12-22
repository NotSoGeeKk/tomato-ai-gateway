"""Adapter for providers that expose an OpenAI-compatible API (Groq, OpenRouter, Gemini).

"Compatible" is loose in practice. Quirks seen live (2026-12-21) and normalized here, so
clients always receive standard OpenAI shapes:

  - usage arrives in different places (Groq: twice; OpenRouter: on the last content
    chunk; Gemini: cumulatively on every chunk). We keep the last one seen and emit a
    single usage-only chunk at the end.
  - Gemini streams tool-call deltas WITHOUT `index`, and ends tool-call turns with
    finish_reason "stop". We assign indexes and rewrite the finish reason.
  - Gemini attaches `extra_content.google.thought_signature` to tool calls and requires it
    back on the next turn; other providers reject unknown fields. We keep it for Gemini,
    strip it elsewhere, and add Gemini's documented placeholder signature when a tool
    call came from another provider (e.g. after a fallback).
  - Non-standard delta fields (`reasoning`, `channel`, `reasoning_details`) are dropped;
    chunks that only carried them are skipped. Duplicate finish chunks are dropped.
  - SSE comment lines (OpenRouter ": OPENROUTER PROCESSING") and error objects sent in
    the stream body (with HTTP 200) are handled.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from tomato.catalog import ModelSpec
from tomato.providers.base import Provider, ProviderError, parse_retry_after
from tomato.resources import http_client
from tomato.tokens import estimate_prompt_tokens, estimate_tokens

# Request params we forward. Anything else a client sends is dropped, so one provider's
# strict validation can't fail a request that another would accept.
FORWARDED_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "n",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "logprobs",
        "top_logprobs",
        "user",
        "reasoning_effort",
    }
)
MESSAGE_KEYS = frozenset({"role", "content", "name", "tool_calls", "tool_call_id"})
USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_tokens_details",
    "completion_tokens_details",
)

# Gemini docs: a placeholder signature for function calls that Gemini did not produce.
GEMINI_DUMMY_SIGNATURE = "skip_thought_signature_validator"


@dataclass(frozen=True)
class Quirks:
    drop_params: frozenset[str] = frozenset()
    gemini_signatures: bool = False  # keep/inject extra_content.google.thought_signature
    map_developer_role: bool = True  # "developer" -> "system"
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)  # provider-specific fields


def error_message(text: str) -> str:
    """Pull a readable message out of OpenAI-style or Gemini-style ([{"error":...}]) errors."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text[:300]
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            return str(err.get("message") or err)[:300]
        return str(err)[:300]
    return text[:300]


def normalize_usage(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("prompt_tokens") is None:
        return None
    usage = {k: raw[k] for k in USAGE_KEYS if raw.get(k) is not None}
    usage.setdefault("completion_tokens", 0)
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    if isinstance(raw.get("cost"), int | float):  # OpenRouter: real USD cost
        usage["cost_usd"] = float(raw["cost"])
    return usage


def estimated_usage(body: dict[str, Any], output_text: str) -> dict[str, Any]:
    p, c = estimate_prompt_tokens(body), estimate_tokens(output_text) if output_text else 0
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "estimated": True}


def _clean_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") or {}
    out: dict[str, Any] = {
        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or ""},
    }
    if tc.get("extra_content"):
        out["extra_content"] = tc["extra_content"]
    return out


class StreamNormalizer:
    """Turns one provider's raw stream chunks into standard OpenAI chunks."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.id: str | None = None
        self.created: int | None = None
        self.usage: dict[str, Any] | None = None
        self.output_text: list[str] = []
        self._finished: set[int] = set()
        self._saw_tool: set[int] = set()
        self._next_tool: dict[int, int] = {}
        self._cur_tool: dict[int, int] = {}

    def _tool_delta(self, choice: int, tc: dict[str, Any]) -> dict[str, Any]:
        if isinstance(tc.get("index"), int):
            idx = tc["index"]
        elif tc.get("id"):  # Gemini: no index; a new id means a new call
            idx = self._next_tool.get(choice, 0)
        else:
            idx = self._cur_tool.get(choice, 0)
        if tc.get("id"):
            self._next_tool[choice] = max(self._next_tool.get(choice, 0), idx + 1)
        self._cur_tool[choice] = idx

        out: dict[str, Any] = {"index": idx}
        if tc.get("id"):
            out["id"], out["type"] = tc["id"], "function"
        fn = tc.get("function") or {}
        f: dict[str, Any] = {}
        if fn.get("name"):
            f["name"] = fn["name"]
        if "arguments" in fn:
            f["arguments"] = fn["arguments"] or ""
            self.output_text.append(f["arguments"])
        if f:
            out["function"] = f
        if tc.get("extra_content"):
            out["extra_content"] = tc["extra_content"]
        return out

    def process(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        self.id = self.id or raw.get("id") or f"chatcmpl-{uuid.uuid4().hex}"
        self.created = self.created or raw.get("created") or int(time.time())
        usage = raw.get("usage") or (raw.get("x_groq") or {}).get("usage")
        if usage:
            self.usage = usage  # keep the last one: Gemini's is cumulative

        choices = []
        for ch in raw.get("choices") or []:
            i = ch.get("index", 0)
            delta = ch.get("delta") or {}
            d: dict[str, Any] = {}
            if delta.get("role"):
                d["role"] = "assistant"
            if delta.get("content") is not None:
                d["content"] = delta["content"]
                self.output_text.append(delta["content"])
            if delta.get("refusal"):
                d["refusal"] = delta["refusal"]
            if delta.get("tool_calls"):
                d["tool_calls"] = [self._tool_delta(i, tc) for tc in delta["tool_calls"]]
                self._saw_tool.add(i)
            finish = ch.get("finish_reason")
            if finish:
                if i in self._finished:
                    finish = None  # OpenRouter repeats the finish chunk
                else:
                    self._finished.add(i)
                    if finish == "stop" and i in self._saw_tool:
                        finish = "tool_calls"  # Gemini
            if not d and finish is None:
                continue  # reasoning-only / usage-only chunk
            choices.append({"index": i, "delta": d, "finish_reason": finish})
        if not choices:
            return None
        return {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": choices,
        }

    def usage_chunk(self, body: dict[str, Any]) -> dict[str, Any]:
        usage = normalize_usage(self.usage) or estimated_usage(body, "".join(self.output_text))
        return {
            "id": self.id or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": self.created or int(time.time()),
            "model": self.model_id,
            "choices": [],
            "usage": usage,
        }


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        models: tuple[ModelSpec, ...],
        quirks: Quirks | None = None,
        client: httpx.AsyncClient | None = None,  # injected in tests
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.models = models
        self.quirks = quirks or Quirks()
        self._api_key = api_key
        self._client = client

    # --- request -------------------------------------------------------------------

    def _clean_message(self, m: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in m.items() if k in MESSAGE_KEYS}
        if self.quirks.map_developer_role and out.get("role") == "developer":
            out["role"] = "system"
        if out.get("tool_calls"):
            calls = []
            for tc in out["tool_calls"]:
                call = {
                    "id": tc.get("id"),
                    "type": "function",
                    "function": {
                        "name": (tc.get("function") or {}).get("name", ""),
                        "arguments": (tc.get("function") or {}).get("arguments") or "{}",
                    },
                }
                if self.quirks.gemini_signatures:
                    extra = tc.get("extra_content") or {}
                    if not (extra.get("google") or {}).get("thought_signature"):
                        extra = {"google": {"thought_signature": GEMINI_DUMMY_SIGNATURE}}
                    call["extra_content"] = extra
                calls.append(call)
            out["tool_calls"] = calls
        return out

    def build_payload(self, body: dict[str, Any], model: ModelSpec, stream: bool) -> dict:
        payload: dict[str, Any] = dict(model.default_params)
        payload.update(
            {
                k: v
                for k, v in body.items()
                if k in FORWARDED_PARAMS and k not in self.quirks.drop_params and v is not None
            }
        )
        payload.update(self.quirks.extra_body)
        payload["model"] = model.upstream
        payload["messages"] = [self._clean_message(m) for m in body["messages"]]
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", **self.quirks.extra_headers}

    async def _http(self) -> httpx.AsyncClient:
        return self._client or await http_client.get()

    def _transport_error(self, e: Exception) -> ProviderError:
        if isinstance(e, httpx.TimeoutException):
            return ProviderError(self.name, f"timeout ({type(e).__name__})", kind="timeout")
        if isinstance(e, httpx.LocalProtocolError):
            # The request could not even be built (e.g. an API key with illegal characters
            # in the Authorization header): our configuration, not the network.
            return ProviderError(
                self.name,
                f"request rejected locally ({e}); check this provider's API key",
                kind="provider_config",
                retryable=False,
            )
        return ProviderError(self.name, f"connection error ({type(e).__name__})", kind="connection")

    # --- non-streaming -------------------------------------------------------------

    async def complete(self, body: dict[str, Any], model: ModelSpec) -> dict[str, Any]:
        client = await self._http()
        try:
            r = await client.post(
                f"{self.base_url}/chat/completions",
                json=self.build_payload(body, model, stream=False),
                headers=self._headers(),
            )
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None
        if r.status_code != 200:
            raise ProviderError.from_status(
                self.name,
                r.status_code,
                error_message(r.text),
                parse_retry_after(r.headers.get("retry-after")),
            )
        try:
            raw = r.json()
        except json.JSONDecodeError:
            raise ProviderError(
                self.name, "invalid JSON from provider", kind="server_error"
            ) from None
        if "error" in raw and not raw.get("choices"):
            raise ProviderError(self.name, error_message(r.text), kind="server_error")
        return self.normalize_completion(raw, body, model)

    def normalize_completion(
        self, raw: dict[str, Any], body: dict[str, Any], model: ModelSpec
    ) -> dict[str, Any]:
        choices, text = [], []
        for i, ch in enumerate(raw.get("choices") or []):
            msg = ch.get("message") or {}
            out: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
            text.append(msg.get("content") or "")
            if msg.get("refusal"):
                out["refusal"] = msg["refusal"]
            finish = ch.get("finish_reason")
            if msg.get("tool_calls"):
                out["tool_calls"] = [_clean_tool_call(tc) for tc in msg["tool_calls"]]
                text.extend(tc["function"]["arguments"] for tc in out["tool_calls"])
                if finish in (None, "stop"):
                    finish = "tool_calls"
            choices.append(
                {
                    "index": ch.get("index", i),
                    "message": out,
                    "finish_reason": finish,
                    "logprobs": ch.get("logprobs"),
                }
            )
        if not choices:
            raise ProviderError(self.name, "provider returned no choices", kind="server_error")
        return {
            "id": raw.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": raw.get("created") or int(time.time()),
            "model": model.id,
            "choices": choices,
            "usage": normalize_usage(raw.get("usage")) or estimated_usage(body, "".join(text)),
        }

    # --- streaming -------------------------------------------------------------------

    async def stream(self, body: dict[str, Any], model: ModelSpec) -> AsyncIterator[dict[str, Any]]:
        client = await self._http()
        norm = StreamNormalizer(model.id)
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=self.build_payload(body, model, stream=True),
                headers=self._headers(),
            ) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")
                    raise ProviderError.from_status(
                        self.name,
                        r.status_code,
                        error_message(text),
                        parse_retry_after(r.headers.get("retry-after")),
                    )
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # blank lines, ": keep-alive" comments, event: lines
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        raw = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(raw, list):  # Gemini-style error envelope
                        raw = raw[0] if raw else {}
                    if isinstance(raw, dict) and "error" in raw and not raw.get("choices"):
                        raise ProviderError(self.name, error_message(data), kind="server_error")
                    chunk = norm.process(raw)
                    if chunk is not None:
                        yield chunk
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None
        yield norm.usage_chunk(body)
