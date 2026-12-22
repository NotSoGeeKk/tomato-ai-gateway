"""Semantic response cache: exact layer in Redis, semantic layer in Postgres + pgvector.

What decides a hit (and why it won't serve a wrong answer)
  1. Team isolation: every key and query is scoped to the team.
  2. Scope must match EXACTLY: requested model / route, every message before the last
     user turn (system prompt, earlier turns, tool results), tools, response_format,
     sampling params, and the embedder. Only the LAST user message is compared by meaning.
  3. Exact layer: same normalized last message -> hit (Redis, ~1 ms, no embedding).
  4. Semantic layer: cosine similarity >= the team's threshold (default 0.95; measured on
     gemini-embedding-001: a genuine paraphrase scored 0.917 and a *different* question
     0.915, so similarity alone can't separate them and the bar is strict on purpose).
  5. Entity guard: numbers, ids, PII placeholders, quoted strings, proper nouns and
     negation must be identical. "refund order 4521" vs "refund order 4522" embed at 0.93
     similarity; the guard is what keeps them apart.
  6. Only clean answers are stored: finish_reason "stop", plain text (never tool calls),
     schema-valid when a schema was requested, temperature <= CACHE_MAX_TEMPERATURE.
  Requests are cached in their PII-redacted form, so the cache holds no PII, and an answer
  computed for "[PHONE_1]" is valid for any phone: the model never saw the real value.

Cost control: the (slow, ~400 ms) embedding call only happens when the team actually has
cached entries in this exact scope (a Redis marker, checked in the same round trip as the
exact layer). Unique contexts, e.g. every step of a multi-turn agent run, never embed.
Every cache failure is a miss: the cache can make a request faster, never fail it.
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from tomato.cache.embeddings import EmbeddingError, embed, embedder_id
from tomato.config import get_settings
from tomato.gateway.auth import Principal
from tomato.resources import pg_pool, redis_client
from tomato.tokens import text_of

log = logging.getLogger("tomato.cache")

CACHE_HEADER = "x-tomato-cache"  # request: "skip" (no lookup, no store) | "refresh" (no lookup)
SCOPE_PARAMS = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
)
NEGATIONS = frozenset(
    "not no never none nothing nobody cannot without dont don't doesnt doesn't didnt didn't "
    "isnt isn't wasnt wasn't wont won't cant can't shouldnt shouldn't couldnt couldn't "
    "neither nor stop cancel".split()
)
_REDIS_TIMEOUT_S = 0.15


@dataclass
class CachePlan:
    lookup: bool
    store: bool
    reason: str  # why lookup/store is off, or "ok"
    scope_hash: str = ""
    prompt_text: str = ""
    prompt_hash: str = ""
    entities: str = ""
    embedding: list[float] | None = None
    info: dict[str, Any] = field(default_factory=dict)  # goes into trace metadata


@dataclass(frozen=True)
class Hit:
    entry_id: str
    response: dict[str, Any]  # {"message": {...}, "finish_reason": "stop"}
    model: str
    kind: str  # "exact" | "semantic"
    similarity: float
    usage: dict[str, Any]  # original generation: prompt/completion/total tokens + cost_inr


def _sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def entities(text: str) -> str:
    """Fingerprint of everything in the message that changes the right answer even when
    the meaning barely moves."""
    ents: set[str] = set()
    placeholder = re.compile(r"\[(?:PHONE|EMAIL|AADHAAR|PAN)_\d+\]")
    ents.update(placeholder.findall(text))
    text = placeholder.sub(" ", text)
    ents.update(n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text))
    ids = re.findall(r"(?<![\w-])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])", text)
    ents.update(
        t.lower() for t in ids if re.search(r"\d", t) and re.search(r"[A-Za-z]", t)
    )  # mixed letter+digit ids: ORD-77AB, A12
    ents.update(q.strip().lower() for q in re.findall(r"[\"“']([^\"”']{2,60})[\"”']", text))
    # Proper nouns / acronyms: capitalized words that don't start a sentence.
    for m in re.finditer(r"\b([A-Z][A-Za-z'’&.-]*)", text):
        before = text[: m.start()].rstrip()
        word = m.group(1)
        if len(word) < 2 and word != word.upper():
            continue
        if before and before[-1] not in ".!?\n:" and word.lower() not in ("i", "i'm", "i've"):
            ents.add(word.lower().rstrip(".'’-"))
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & NEGATIONS or re.search(r"\b\w+n't\b", text.lower()):
        ents.add("~neg")
    return "|".join(sorted(ents))


def _normalize_prompt(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(" ?!.")


def plan(
    body: dict[str, Any],
    principal: Principal,
    header: str | None,
    route_header: str | None,
    chaos: bool = False,
) -> CachePlan:
    s = get_settings()
    mode = (header or "").strip().lower()
    if not s.cache_enabled or not principal.cache_enabled:
        return CachePlan(False, False, "disabled")
    if mode in ("skip", "no-store", "off"):
        return CachePlan(False, False, "skip_header")
    if chaos:
        # A chaos test must exercise real provider failure and fallback, not a cached answer.
        return CachePlan(False, False, "chaos_test")
    messages = body.get("messages") or []
    last = messages[-1] if messages else {}
    text = text_of(last.get("content")) if last.get("role") == "user" else ""
    if not text.strip():
        return CachePlan(False, False, "last_message_not_user_text")
    if len(text) > s.cache_max_prompt_chars:
        return CachePlan(False, False, "prompt_too_long")
    temp = body.get("temperature")
    if temp is not None and float(temp) > s.cache_max_temperature:
        return CachePlan(False, False, "high_temperature")
    if (body.get("n") or 1) != 1 or body.get("logprobs"):
        return CachePlan(False, False, "n_or_logprobs")
    scope = {
        "v": 1,
        "embedder": embedder_id(),
        "model": body.get("model", "auto"),
        "route": (route_header or "").strip().lower(),
        "history": messages[:-1],
        "params": {k: body[k] for k in SCOPE_PARAMS if body.get(k) is not None},
    }
    return CachePlan(
        lookup=mode != "refresh",
        store=True,
        reason="refresh_header" if mode == "refresh" else "ok",
        scope_hash=_sha(scope),
        prompt_text=text,
        prompt_hash=_sha(_normalize_prompt(text)),
        entities=entities(text),
    )


def _exact_key(team: str, p: CachePlan) -> str:
    return f"tomato:cache:x:{{{team}}}:{p.scope_hash}:{p.prompt_hash}"


def _scope_key(team: str, p: CachePlan) -> str:
    return f"tomato:cache:p:{{{team}}}:{p.scope_hash}"


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


async def lookup(p: CachePlan, principal: Principal) -> Hit | None:
    if not p.lookup:
        p.info["result"] = p.reason
        return None
    s = get_settings()
    started = time.perf_counter()
    try:
        redis = await redis_client.get()
        async with redis.pipeline(transaction=False) as pipe:
            pipe.get(_exact_key(principal.team_id, p))
            pipe.exists(_scope_key(principal.team_id, p))
            exact, has_scope = await asyncio.wait_for(pipe.execute(), timeout=_REDIS_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        p.info["result"] = f"redis_error:{type(e).__name__}"
        return None
    if exact:
        entry = json.loads(exact)
        p.info.update(result="hit_exact", ms=round((time.perf_counter() - started) * 1000, 1))
        return Hit(
            entry["id"], entry["response"], entry["model"], "exact", 1.0, entry.get("usage") or {}
        )
    if not has_scope:
        p.info["result"] = "miss_empty_scope"  # nothing cached here: skip the embedding call
        return None

    try:
        t = time.perf_counter()
        p.embedding = await asyncio.wait_for(
            embed(p.prompt_text), timeout=s.cache_embedding_timeout_s
        )
        p.info["embed_ms"] = round((time.perf_counter() - t) * 1000, 1)
        pool = await pg_pool.get()
        rows = await pool.fetch(
            """
            select id, response, model, entities, usage,
                   1 - (embedding <=> $1::vector) as similarity
            from semantic_cache
            where team_id = $2::uuid and scope_hash = $3 and expires_at > now()
            order by embedding <=> $1::vector
            limit $4
            """,
            _vec(p.embedding),
            principal.team_id,
            p.scope_hash,
            s.cache_candidates,
        )
    except (TimeoutError, EmbeddingError) as e:
        p.info["result"] = f"embed_error:{type(e).__name__}:{e}"[:80]
        return None
    except Exception as e:  # noqa: BLE001
        p.info["result"] = f"db_error:{type(e).__name__}"
        return None

    p.info["ms"] = round((time.perf_counter() - started) * 1000, 1)
    threshold = principal.cache_threshold
    best = float(rows[0]["similarity"]) if rows else None
    p.info["best_similarity"] = round(best, 4) if best is not None else None
    rejected = 0
    for row in rows:
        sim = float(row["similarity"])
        if sim < threshold:
            break
        if row["entities"] != p.entities:
            rejected += 1  # similar wording, different specifics: never serve it
            continue
        p.info.update(result="hit_semantic", similarity=round(sim, 4))
        response, usage = row["response"], row["usage"]
        return Hit(
            str(row["id"]),
            json.loads(response) if isinstance(response, str) else response,
            row["model"],
            "semantic",
            sim,
            (json.loads(usage) if isinstance(usage, str) else usage) or {},
        )
    p.info["result"] = "miss_entity_guard" if rejected else "miss_below_threshold"
    if rejected:
        p.info["entity_rejections"] = rejected
    return None


def storable(message: dict[str, Any], finish_reason: str | None) -> bool:
    return (
        finish_reason == "stop"
        and not message.get("tool_calls")
        and isinstance(message.get("content"), str)
        and bool(message["content"].strip())
    )


async def store(
    p: CachePlan,
    principal: Principal,
    message: dict[str, Any],
    finish_reason: str | None,
    model_id: str,
    usage: dict[str, Any] | None,
    cost_inr: float = 0.0,
) -> None:
    """Save a (PII-redacted) answer. Runs after the response is sent; never raises."""
    if not p.store or not storable(message, finish_reason):
        return
    response = {
        "message": {"role": "assistant", "content": message["content"]},
        "finish_reason": "stop",
    }
    u = usage or {}
    saved_usage = {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "total_tokens": int(u.get("total_tokens") or 0),
        "cost_inr": round(float(cost_inr), 6),
    }
    ttl = int(principal.cache_ttl_seconds)
    entry_id = str(uuid.uuid4())
    # 1. Exact layer first: no embedding needed, so an identical request moments later hits
    #    (and exact hits keep working even if the embedding API is down).
    try:
        redis = await redis_client.get()
        entry = json.dumps(
            {"id": entry_id, "response": response, "model": model_id, "usage": saved_usage}
        )
        await redis.set(_exact_key(principal.team_id, p), entry, ex=ttl)
    except Exception as e:  # noqa: BLE001
        log.warning("cache exact store failed: %s", type(e).__name__)
        return
    # 2. Semantic layer: embedding (~400 ms) + row, then mark the scope as non-empty.
    try:
        embedding = p.embedding or await asyncio.wait_for(embed(p.prompt_text), timeout=10)
        pool = await pg_pool.get()
        entry_id = await pool.fetchval(
            """
            insert into semantic_cache (id, team_id, scope_hash, prompt_hash, prompt_text,
                                        entities, embedding, response, model, usage, expires_at)
            values ($1::uuid, $2::uuid, $3, $4, $5, $6, $7::vector, $8::jsonb, $9, $10::jsonb,
                    now() + make_interval(secs => $11))
            on conflict on constraint semantic_cache_key do update set
                prompt_text = excluded.prompt_text, entities = excluded.entities,
                embedding = excluded.embedding, response = excluded.response,
                model = excluded.model, usage = excluded.usage, expires_at = excluded.expires_at
            returning id
            """,
            entry_id,
            principal.team_id,
            p.scope_hash,
            p.prompt_hash,
            p.prompt_text,
            p.entities,
            _vec(embedding),
            json.dumps(response),
            model_id,
            json.dumps(saved_usage),
            float(ttl),
        )
        await redis.set(_scope_key(principal.team_id, p), 1, ex=ttl)
    except Exception as e:  # noqa: BLE001
        log.warning("cache semantic store failed: %s", type(e).__name__)


async def record_hit(entry_id: str) -> None:
    try:
        pool = await pg_pool.get()
        await pool.execute(
            "update semantic_cache set hits = hits + 1, last_hit_at = now() where id = $1::uuid",
            entry_id,
        )
    except Exception:  # noqa: BLE001
        pass


async def sweep_expired() -> int:
    pool = await pg_pool.get()
    return int(
        await pool.fetchval(
            "with d as (delete from semantic_cache where expires_at <= now() returning 1)"
            " select count(*) from d"
        )
    )


async def purge(team_id: str | None = None) -> int:
    pool = await pg_pool.get()
    n = await pool.fetchval(
        "with d as (delete from semantic_cache where $1::uuid is null or team_id = $1::uuid"
        " returning 1) select count(*) from d",
        team_id,
    )
    redis = await redis_client.get()
    pattern = f"tomato:cache:*:{{{team_id}}}:*" if team_id else "tomato:cache:*"
    keys = [k async for k in redis.scan_iter(match=pattern, count=500)]
    for i in range(0, len(keys), 500):
        await redis.delete(*keys[i : i + 500])
    return int(n)


async def stats() -> list[dict[str, Any]]:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        """
        select c.team_id, coalesce(t.name, c.team_id::text) as team_name,
               count(*) filter (where c.expires_at > now()) as entries,
               coalesce(sum(c.hits), 0) as hits
        from semantic_cache c left join teams t on t.id = c.team_id
        group by 1, 2 order by hits desc
        """
    )
    return [
        {
            "team_id": str(r["team_id"]),
            "team_name": r["team_name"],
            "entries": r["entries"],
            "hits": int(r["hits"]),
        }
        for r in rows
    ]
