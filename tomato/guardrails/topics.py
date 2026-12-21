"""Blocked-topics policy (per team: teams.blocked_topics).

Checked on the latest user message, AFTER PII redaction, before any provider call.

  1. Keyword pass (microseconds): each topic matches as a word stem, so "politics" also
     catches "political" / "politician", "crypto" catches "cryptocurrency", and multi-word
     topics match as a phrase.
  2. Classifier pass, only if the keyword pass found nothing: a small fast model
     (GUARDRAIL_CLASSIFIER_MODELS, first available) answers in JSON whether the message is
     about a blocked topic. Bounded by GUARDRAIL_CLASSIFIER_TIMEOUT_S; verdicts are cached
     in-process. If the classifier is unavailable it fails OPEN (keyword blocking still
     applies) and the trace records that.

Teams without blocked topics pay nothing. The classifier sees only redacted text.
"""

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from tomato.config import get_settings
from tomato.providers import available_models, registry
from tomato.tokens import text_of

log = logging.getLogger("tomato.topics")

_CACHE_TTL_S = 600.0
_CACHE_MAX = 4096
_cache: dict[str, tuple[float, str | None]] = {}


@dataclass(frozen=True)
class Verdict:
    topic: str
    via: str  # "keyword" | "classifier"


def latest_user_text(body: dict[str, Any]) -> str:
    for m in reversed(body.get("messages") or []):
        if m.get("role") == "user":
            return text_of(m.get("content"))
    return ""


def _topic_regex(topic: str) -> re.Pattern[str]:
    words = [w for w in re.split(r"\W+", topic.lower()) if w]
    if not words:
        return re.compile(r"(?!x)x")  # matches nothing
    last = words[-1]
    if len(last) > 4 and last.endswith("s"):
        last = last[:-1]  # politics -> politic(s|al|ian)
    parts = [re.escape(w) for w in words[:-1]] + [re.escape(last)]
    return re.compile(r"\b" + r"\W+".join(parts), re.IGNORECASE)


def keyword_match(text: str, topics: tuple[str, ...]) -> str | None:
    for t in topics:
        if t.strip() and _topic_regex(t).search(text):
            return t
    return None


CLASSIFIER_PROMPT = """You are a strict content-policy classifier for an internal AI gateway.
Blocked topics:
{topics}

Decide whether the user's message asks about, requests help with, or discusses any blocked
topic. Messages that only mention a word in an unrelated sense are NOT blocked.
Reply with JSON only: {{"blocked": true or false, "topic": "<the exact blocked topic, or null>"}}"""


async def _classify_llm(text: str, topics: tuple[str, ...]) -> tuple[str | None, dict]:
    """Returns (blocked topic or None, info for the trace). Raises on failure."""
    s = get_settings()
    by_id = {m.id: m for m in available_models()}
    providers = registry()
    model = next((by_id[m] for m in s.guardrail_classifier_models if m in by_id), None)
    if model is None:
        raise RuntimeError("no classifier model available")
    body = {
        "messages": [
            {
                "role": "system",
                "content": CLASSIFIER_PROMPT.format(topics="\n".join(f"- {t}" for t in topics)),
            },
            {"role": "user", "content": text[:4000]},
        ],
        "temperature": 0,
        "max_tokens": 200,
        "response_format": {"type": "json_object"},
    }
    started = time.perf_counter()
    out = await providers[model.provider].complete(body, model)
    content = (out["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    verdict = json.loads(m.group(0) if m else content)
    info = {
        "model": model.id,
        "ms": round((time.perf_counter() - started) * 1000, 1),
        "tokens": (out.get("usage") or {}).get("total_tokens"),
    }
    if not verdict.get("blocked"):
        return None, info
    said = str(verdict.get("topic") or "").strip().lower()
    for t in topics:
        if t.lower() == said or (said and (said in t.lower() or t.lower() in said)):
            return t, info
    return topics[0], info  # blocked, but the model named the topic loosely


async def check(body: dict[str, Any], topics: tuple[str, ...], meta: dict) -> Verdict | None:
    """Return the blocked topic this request hits, or None. Records details in meta."""
    topics = tuple(t for t in topics if t and t.strip())
    if not topics:
        return None
    text = latest_user_text(body)
    if not text.strip():
        return None
    hit = keyword_match(text, topics)
    if hit:
        return Verdict(hit, "keyword")

    key = hashlib.sha256(json.dumps([sorted(topics), text]).encode()).hexdigest()
    now = time.monotonic()
    cached = _cache.get(key)
    if cached and cached[0] > now:
        meta["topic_classifier"] = {"cached": True}
        return Verdict(cached[1], "classifier") if cached[1] else None

    s = get_settings()
    try:
        topic, info = await asyncio.wait_for(
            _classify_llm(text, topics), timeout=s.guardrail_classifier_timeout_s
        )
    except Exception as e:  # noqa: BLE001 - fail open: keyword policy still applied
        meta["topic_classifier"] = {"error": type(e).__name__}
        log.warning("topic classifier unavailable (%s): keyword-only", type(e).__name__)
        return None
    meta["topic_classifier"] = info
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = (now + _CACHE_TTL_S, topic)
    return Verdict(topic, "classifier") if topic else None
