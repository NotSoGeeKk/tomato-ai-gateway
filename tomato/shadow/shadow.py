"""Shadow traffic: replay a sample of real requests against a candidate model and compare.

Hot path cost: none. The decision to shadow is made in a post-response hook (after the
client has its answer): pick the team's (or the global) shadow config from an in-process
cache, roll the sample rate, check the per-day cap (one Redis INCR), and XADD the
PII-redacted request plus the primary answer and its metrics to a Redis Stream.

A background job (in-process on Render, /internal/shadow/tick from the cron elsewhere)
consumes the stream: it calls the candidate directly through the provider registry, then
compares the two answers: embedding similarity, latency, ₹ cost, tokens, tool-call
agreement (same tool, same arguments), JSON validity when JSON was requested, and on a
sample, a pairwise LLM judge with the A/B order randomized (removes position bias).

Shadow calls are billed to the platform, never to the team's budget: the team didn't ask
for them. Never shadowed: cache hits, chaos tests, eval runs, pinned-only (load-test)
models, n > 1, and requests already served by the candidate.
"""

import asyncio
import json
import logging
import math
import random
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from redis.exceptions import ResponseError

from tomato.cache.embeddings import embed
from tomato.catalog import ModelSpec
from tomato.config import get_settings
from tomato.guardrails import schema as schema_mod
from tomato.providers import ProviderError, registry
from tomato.providers import _hidden as hidden_provider
from tomato.resources import pg_pool, redis_client

log = logging.getLogger("tomato.shadow")

GROUP = "shadow-workers"
_CONFIG_CACHE_S = 15.0
_configs: tuple[float, dict[str | None, dict]] = (0.0, {})


def clear_cache() -> None:
    global _configs
    _configs = (0.0, {})


async def _active_configs() -> dict[str | None, dict]:
    """{team_id or None (global): config}; refreshed every 15 s."""
    global _configs
    now = time.monotonic()
    if _configs[0] > now:
        return _configs[1]
    pool = await pg_pool.get()
    rows = await pool.fetch("select * from shadow_configs where enabled order by created_at desc")
    out: dict[str | None, dict] = {}
    for r in rows:
        key = str(r["team_id"]) if r["team_id"] else None
        out.setdefault(key, {**dict(r), "id": str(r["id"])})  # newest wins
    _configs = (now + _CONFIG_CACHE_S, out)
    return out


def _all_models() -> dict[str, ModelSpec]:
    return {m.id: m for p in registry().values() for m in p.models}


async def maybe_enqueue(
    *,
    team_id: str,
    request_id: str,
    body: dict[str, Any],
    served: ModelSpec,
    content: str | None,
    tool_calls: list[dict] | None,
    latency_ms: float,
    cost_inr: float,
    tokens: int | None,
    session: str | None,
    chaos: bool,
    prompt_preview: str,
) -> bool:
    """Post-response: decide whether to shadow this request; queue it if so."""
    if chaos or (session or "").startswith("eval:") or hidden_provider(served.provider):
        return False
    if (body.get("n") or 1) != 1:
        return False
    configs = await _active_configs()
    cfg = configs.get(team_id) or configs.get(None)
    if cfg is None or cfg["candidate_model"] == served.id:
        return False
    if random.random() >= cfg["sample_rate"]:
        return False
    s = get_settings()
    redis = await redis_client.get()
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    cap_key = f"tomato:shadow:day:{cfg['id']}:{day}"
    if int(await redis.incr(cap_key)) > cfg["max_daily"]:
        return False
    await redis.expire(cap_key, 2 * 86400)
    request = {k: v for k, v in body.items() if k not in ("stream", "stream_options", "mock")}
    job = {
        "config_id": cfg["id"],
        "request_id": request_id,
        "team_id": team_id,
        "body": request,
        "prompt_preview": prompt_preview[:300],
        "primary": {
            "model": served.id,
            "content": content,
            "tool_calls": tool_calls or [],
            "latency_ms": round(latency_ms, 1),
            "cost_inr": round(cost_inr, 6),
            "tokens": tokens,
        },
    }
    await redis.xadd(
        s.shadow_stream,
        {"j": json.dumps(job, default=str)},
        maxlen=s.shadow_stream_maxlen,
        approximate=True,
    )
    return True


# --- comparison --------------------------------------------------------------------------


def _norm_args(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw or "{}"), sort_keys=True)
    except json.JSONDecodeError:
        return (raw or "").strip()


def tool_agreement(primary: list[dict], candidate: list[dict]) -> bool | None:
    if not primary and not candidate:
        return None
    a = sorted((t.get("name", ""), _norm_args(t.get("arguments", ""))) for t in primary)
    b = sorted((t.get("name", ""), _norm_args(t.get("arguments", ""))) for t in candidate)
    return a == b


def _answer_text(content: str | None, tool_calls: list[dict]) -> str:
    if content and content.strip():
        return content
    return " ".join(f"{t.get('name')}({t.get('arguments')})" for t in tool_calls)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


async def similarity(a: str, b: str) -> float | None:
    if not a.strip() or not b.strip():
        return None
    try:
        ea, eb = await asyncio.gather(embed(a[:4000]), embed(b[:4000]))
    except Exception:  # noqa: BLE001 - similarity is optional
        return None
    return round(_cosine(ea, eb), 4)


JUDGE_PROMPT = (
    "You compare two assistant replies to the same conversation. Decide which reply better "
    "follows the instructions and answers correctly and helpfully. Ignore length unless it "
    "hurts the answer. Placeholders like [PHONE_1] are redacted personal data; treat them as "
    'real values. Reply with JSON only: {"winner": "A" or "B" or "tie", "reason": "<one '
    'sentence>"}'
)


def _conversation_excerpt(body: dict[str, Any]) -> str:
    lines = []
    for m in (body.get("messages") or [])[-8:]:
        c = m.get("content")
        text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        lines.append(f"[{m.get('role')}] {str(text)[:1500]}")
    return "\n".join(lines)


async def judge(
    body: dict[str, Any], primary: str, candidate: str, judge_model: str
) -> tuple[str | None, str | None]:
    """('candidate'|'primary'|'tie', reason). The two replies are shown in random order."""
    models = _all_models()
    spec = models.get(judge_model)
    if spec is None:
        return None, f"judge model {judge_model} unavailable"
    swap = random.random() < 0.5  # candidate shown as A half the time
    a, b = (candidate, primary) if swap else (primary, candidate)
    req = {
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Conversation:\n{_conversation_excerpt(body)}\n\n"
                f"Reply A:\n{a[:3000]}\n\nReply B:\n{b[:3000]}",
            },
        ],
        "temperature": 0,
        "max_tokens": 400,
        "response_format": {"type": "json_object"},
    }
    try:
        out = await registry()[spec.provider].complete(req, spec)
    except ProviderError as e:
        return None, f"judge failed: {e.kind}"
    value, _, err = schema_mod.extract_json(out["choices"][0]["message"].get("content"))
    if err or not isinstance(value, dict):
        return None, "judge gave no verdict"
    w = str(value.get("winner", "")).strip().upper()
    reason = str(value.get("reason", ""))[:300]
    if w == "TIE":
        return "tie", reason
    if w not in ("A", "B"):
        return None, "judge gave no verdict"
    candidate_won = (w == "A") == swap
    return ("candidate" if candidate_won else "primary"), reason


# --- worker ------------------------------------------------------------------------------


async def _ensure_group() -> None:
    redis = await redis_client.get()
    try:
        await redis.xgroup_create(get_settings().shadow_stream, GROUP, id="0", mkstream=True)
    except ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


async def _run_job(job: dict[str, Any]) -> dict[str, Any]:
    s = get_settings()
    pool = await pg_pool.get()
    cfg = await pool.fetchrow("select * from shadow_configs where id = $1::uuid", job["config_id"])
    if cfg is None:
        return {"skipped": "config deleted"}
    primary = job["primary"]
    row: dict[str, Any] = {
        "config_id": job["config_id"],
        "request_id": job["request_id"],
        "team_id": job["team_id"],
        "primary_model": primary["model"],
        "candidate_model": cfg["candidate_model"],
        "prompt_preview": job["prompt_preview"],
        "primary_output": _answer_text(primary["content"], primary["tool_calls"])[:8000],
        "primary_latency_ms": primary["latency_ms"],
        "primary_cost_inr": primary["cost_inr"],
        "primary_tokens": primary["tokens"],
    }
    spec = _all_models().get(cfg["candidate_model"])
    body = job["body"]
    wants_json = schema_mod.requested(body) if body.get("response_format") else None
    if spec is None:
        row["error"] = f"candidate {cfg['candidate_model']} is not available"
    else:
        started = time.perf_counter()
        try:
            out = await asyncio.wait_for(
                registry()[spec.provider].complete(body, spec), s.shadow_candidate_timeout_s
            )
        except (ProviderError, TimeoutError) as e:
            row["error"] = f"{type(e).__name__}: {getattr(e, 'message', '') or e}"[:300]
            out = None
        if out is not None:
            msg = out["choices"][0]["message"]
            usage = out.get("usage") or {}
            cand_tools = [
                {"name": t["function"]["name"], "arguments": t["function"]["arguments"]}
                for t in msg.get("tool_calls") or []
            ]
            cand_text = _answer_text(msg.get("content"), cand_tools)
            cost = (
                usage["cost_usd"] * s.usd_inr
                if isinstance(usage.get("cost_usd"), int | float)
                else spec.cost_inr(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            )
            row.update(
                candidate_output=cand_text[:8000],
                candidate_latency_ms=round((time.perf_counter() - started) * 1000, 1),
                candidate_cost_inr=round(cost, 6),
                candidate_tokens=usage.get("total_tokens"),
                tool_agree=tool_agreement(primary["tool_calls"], cand_tools),
                similarity=await similarity(row["primary_output"], cand_text),
            )
            if wants_json is not None:
                row["primary_json_valid"] = (
                    schema_mod.check_reply(primary["content"], wants_json)[0] is not None
                )
                row["candidate_json_valid"] = (
                    schema_mod.check_reply(msg.get("content"), wants_json)[0] is not None
                )
            if random.random() < cfg["judge_rate"] and row["primary_output"] and cand_text:
                verdict, reason = await judge(
                    body,
                    row["primary_output"],
                    cand_text,
                    cfg["judge_model"] or s.shadow_default_judge,
                )
                row.update(judge_verdict=verdict, judge_reason=reason)
    cols = list(row)
    await pool.execute(
        f"insert into shadow_results ({', '.join(cols)}) values "
        f"({', '.join(f'${i + 1}' for i in range(len(cols)))})"
        " on conflict on constraint shadow_results_once do nothing",
        *[row[c] for c in cols],
    )
    return row


async def tick(max_seconds: float = 20.0, batch: int = 4) -> dict[str, Any]:
    """Consume queued shadow jobs until the queue is empty or time is up."""
    s = get_settings()
    await _ensure_group()
    redis = await redis_client.get()
    consumer = f"shadow-{uuid.uuid4().hex[:8]}"
    started = time.monotonic()
    done = errors = 0
    try:
        claimed = await redis.xautoclaim(
            s.shadow_stream, GROUP, consumer, min_idle_time=300_000, start_id="0-0", count=batch
        )
        pending = list(claimed[1]) if claimed else []
        while time.monotonic() - started < max_seconds:
            if not pending:
                resp = await redis.xreadgroup(GROUP, consumer, {s.shadow_stream: ">"}, count=batch)
                pending = list(resp[0][1]) if resp and resp[0][1] else []
                if not pending:
                    break
            entries, pending = pending, []
            results = await asyncio.gather(
                *(_run_job(json.loads(fields["j"])) for _, fields in entries),
                return_exceptions=True,
            )
            for r in results:
                if isinstance(r, Exception):
                    errors += 1
                    log.warning("shadow job failed: %s", type(r).__name__)
                else:
                    done += 1
            ids = [i for i, _ in entries]
            await redis.xack(s.shadow_stream, GROUP, *ids)
            await redis.xdel(s.shadow_stream, *ids)
    finally:
        try:
            if not await redis.xpending_range(s.shadow_stream, GROUP, "-", "+", 1, consumer):
                await redis.xgroup_delconsumer(s.shadow_stream, GROUP, consumer)
        except Exception:  # noqa: BLE001
            pass
    return {
        "processed": done,
        "failed": errors,
        "backlog": await redis.xlen(s.shadow_stream),
        "seconds": round(time.monotonic() - started, 2),
    }


# --- report ------------------------------------------------------------------------------


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


async def report(config_id: str) -> dict[str, Any]:
    pool = await pg_pool.get()
    cfg = await pool.fetchrow("select * from shadow_configs where id = $1::uuid", config_id)
    if cfg is None:
        return {}
    rows = await pool.fetch(
        "select * from shadow_results where config_id = $1::uuid order by created_at desc",
        config_id,
    )
    ok = [r for r in rows if not r["error"]]

    def nums(col):
        return [float(r[col]) for r in ok if r[col] is not None]

    sims = [round(x, 4) for x in nums("similarity")]
    verdicts = [r["judge_verdict"] for r in ok if r["judge_verdict"]]
    tools = [r["tool_agree"] for r in ok if r["tool_agree"] is not None]
    pj = [r["primary_json_valid"] for r in ok if r["primary_json_valid"] is not None]
    cj = [r["candidate_json_valid"] for r in ok if r["candidate_json_valid"] is not None]
    p_cost, c_cost = sum(nums("primary_cost_inr")), sum(nums("candidate_cost_inr"))

    def rate(xs):
        return round(sum(1 for x in xs if x) / len(xs), 4) if xs else None

    worst = sorted((r for r in ok if r["similarity"] is not None), key=lambda r: r["similarity"])
    return {
        "config": {
            "id": str(cfg["id"]),
            "team_id": str(cfg["team_id"]) if cfg["team_id"] else None,
            "candidate_model": cfg["candidate_model"],
            "sample_rate": cfg["sample_rate"],
            "judge_rate": cfg["judge_rate"],
            "max_daily": cfg["max_daily"],
            "enabled": cfg["enabled"],
        },
        "compared": len(ok),
        "candidate_errors": len(rows) - len(ok),
        "primary_models": sorted({r["primary_model"] for r in ok}),
        "latency_ms": {
            "primary_p50": _pct(nums("primary_latency_ms"), 0.5),
            "primary_p95": _pct(nums("primary_latency_ms"), 0.95),
            "candidate_p50": _pct(nums("candidate_latency_ms"), 0.5),
            "candidate_p95": _pct(nums("candidate_latency_ms"), 0.95),
        },
        "cost_inr": {
            "primary_total": round(p_cost, 6),
            "candidate_total": round(c_cost, 6),
            "candidate_vs_primary": round(c_cost / p_cost, 3) if p_cost else None,
        },
        "similarity": {
            "mean": round(sum(sims) / len(sims), 4) if sims else None,
            "p10": _pct(sims, 0.10),
            "n": len(sims),
        },
        "judge": {
            "n": len(verdicts),
            "candidate_wins": rate([v == "candidate" for v in verdicts]),
            "primary_wins": rate([v == "primary" for v in verdicts]),
            "ties": rate([v == "tie" for v in verdicts]),
        },
        "tool_agreement": {"rate": rate(tools), "n": len(tools)},
        "json_valid": {"primary": rate(pj), "candidate": rate(cj), "n": len(pj)},
        "biggest_disagreements": [
            {
                "request_id": r["request_id"],
                "similarity": round(float(r["similarity"]), 4),
                "prompt": r["prompt_preview"],
                "primary": (r["primary_output"] or "")[:300],
                "candidate": (r["candidate_output"] or "")[:300],
                "judge": r["judge_verdict"],
                "judge_reason": r["judge_reason"],
            }
            for r in worst[:5]
        ],
        "recent_errors": [r["error"] for r in rows if r["error"]][:5],
    }
