"""Per-key rate limits and per-team budgets, enforced in Redis with atomic Lua scripts.

Rate limit (per API key, requests per minute)
  Sliding-window log: a sorted set of request timestamps. "rpm: 5" means at most 5
  requests in ANY 60 s window, exactly; a rejected request doesn't consume a slot.
  Retry-After is the time until the oldest request leaves the window.

Budgets (per team: rupees and/or tokens, per day | month | total; day/month in IST)
  Money is kept as integer micro-rupees (1e-6 ₹) so accounting never drifts.
  - reserve (before calling a provider): the request is admitted if
        spent + reserved_by_in_flight_requests < budget
    and then reserves its own estimate (prompt estimate + max_tokens, or a default,
    priced at the first model in its chain). One request is always admitted while any
    budget is left; reservations stop a burst of concurrent requests from all slipping
    through when the budget is nearly gone.
  - settle (after the response): the reservation is dropped and the ACTUAL cost and
    tokens are added, from the provider's reported usage (OpenRouter's reported cost
    in ₹ when present). Failed requests just release their reservation.
  - A reservation that is never settled (crashed instance) expires after
    BUDGET_RESERVATION_TTL_S.
  Redis is the fast counter; the traces table is the ledger. If a period's counters are
  missing (new period, flushed Redis), they are rebuilt from the traces.

Both fail OPEN within LIMITS_REDIS_TIMEOUT_MS: a Redis outage must not take the gateway
down. Spend is still recorded in traces, so overspend during an outage is visible.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from redis.exceptions import NoScriptError

from tomato.config import get_settings
from tomato.errors import budget_exceeded, rate_limited
from tomato.gateway.auth import Principal
from tomato.resources import pg_pool, redis_client

log = logging.getLogger("tomato.limits")

MICRO = 1_000_000  # micro-rupees per rupee

RATE_LUA = """
local now, window, limit = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
local n = redis.call('ZCARD', KEYS[1])
if n >= limit then
  local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  return {0, n, tostring(tonumber(oldest[2]) + window - now)}
end
redis.call('ZADD', KEYS[1], now, ARGV[4])
redis.call('PEXPIRE', KEYS[1], math.ceil(window))
local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
return {1, n + 1, tostring(tonumber(oldest[2]) + window - now)}
"""

# KEYS: spent_micro, tokens, resv_hash, resv_zset
# ARGV: now, budget_micro(-1 = none), token_budget(-1), est_micro, est_tokens, req_id,
#       resv_ttl, key_ttl
RESERVE_LUA = """
if redis.call('EXISTS', KEYS[1]) == 0 then return {-1, '', '0', '0'} end
local now = tonumber(ARGV[1])
local stale = redis.call('ZRANGEBYSCORE', KEYS[4], '-inf', now)
for _, id in ipairs(stale) do redis.call('HDEL', KEYS[3], id) end
redis.call('ZREMRANGEBYSCORE', KEYS[4], '-inf', now)
local spent = tonumber(redis.call('GET', KEYS[1]) or '0')
local toks = tonumber(redis.call('GET', KEYS[2]) or '0')
local rm, rt = 0, 0
for _, v in ipairs(redis.call('HVALS', KEYS[3])) do
  local a, b = string.match(v, '(%d+):(%d+)')
  rm = rm + tonumber(a); rt = rt + tonumber(b)
end
local budget, tbudget = tonumber(ARGV[2]), tonumber(ARGV[3])
if budget >= 0 and spent + rm >= budget then
  return {0, 'inr', tostring(spent), tostring(rm)}
end
if tbudget >= 0 and toks + rt >= tbudget then
  return {0, 'tokens', tostring(toks), tostring(rt)}
end
redis.call('HSET', KEYS[3], ARGV[6], ARGV[4] .. ':' .. ARGV[5])
redis.call('ZADD', KEYS[4], now + tonumber(ARGV[7]), ARGV[6])
for i = 1, 4 do redis.call('EXPIRE', KEYS[i], tonumber(ARGV[8])) end
return {1, '', tostring(spent), tostring(rm)}
"""

# KEYS: spent_micro, tokens, resv_hash, resv_zset   ARGV: req_id, micro, tokens, key_ttl
SETTLE_LUA = """
redis.call('HDEL', KEYS[3], ARGV[1])
redis.call('ZREM', KEYS[4], ARGV[1])
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
local m, t = tonumber(ARGV[2]), tonumber(ARGV[3])
if m > 0 then redis.call('INCRBY', KEYS[1], m) end
if t > 0 then redis.call('INCRBY', KEYS[2], t) end
for i = 1, 2 do redis.call('EXPIRE', KEYS[i], tonumber(ARGV[4])) end
return 1
"""

_sha: dict[str, str] = {}


async def _run(name: str, script: str, keys: list[str], args: list) -> list | int:
    redis = await redis_client.get()

    async def call():
        sha = _sha.get(name)
        try:
            if sha is None:
                raise NoScriptError("not loaded")
            return await redis.evalsha(sha, len(keys), *keys, *args)
        except NoScriptError:
            _sha[name] = await redis.script_load(script)
            return await redis.evalsha(_sha[name], len(keys), *keys, *args)

    return await asyncio.wait_for(call(), timeout=get_settings().limits_redis_timeout_ms / 1000)


def _s(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


# --- rate limit ------------------------------------------------------------------------


@dataclass(frozen=True)
class RateResult:
    limit: int
    remaining: int
    reset_s: float

    def headers(self) -> dict[str, str]:
        return {
            "x-ratelimit-limit-requests": str(self.limit),
            "x-ratelimit-remaining-requests": str(max(self.remaining, 0)),
            "x-ratelimit-reset-requests": f"{max(self.reset_s, 0):.1f}s",
        }


async def check_rate(principal: Principal, request_id: str) -> RateResult | None:
    """Count this request against the key's RPM. Raises a 429 APIError when over.
    Returns None if Redis is unavailable (fail open)."""
    window_ms = get_settings().rate_limit_window_s * 1000
    now_ms = time.time() * 1000
    try:
        ok, n, reset_ms = await _run(
            "rate",
            RATE_LUA,
            [f"tomato:rl:{{{principal.key_id}}}"],
            [now_ms, window_ms, principal.rpm, request_id],
        )
    except Exception as e:  # noqa: BLE001
        log.warning("rate limiter unavailable (%s): failing open", type(e).__name__)
        return None
    reset_s = float(_s(reset_ms)) / 1000
    result = RateResult(principal.rpm, principal.rpm - int(n), reset_s)
    if int(ok) == 0:
        window = get_settings().rate_limit_window_s
        raise rate_limited(
            f"Rate limit reached for this API key: {principal.rpm} requests per "
            f"{window:g}s. Retry in {reset_s:.1f}s.",
            reset_s,
            RateResult(principal.rpm, 0, reset_s).headers(),
        )
    return result


# --- budget periods --------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    id: str  # "2026-12-21" | "2026-12" | "all"
    starts_at: datetime | None
    resets_at: datetime | None

    def seconds_to_reset(self) -> float | None:
        if self.resets_at is None:
            return None
        return max((self.resets_at - datetime.now(self.resets_at.tzinfo)).total_seconds(), 0)


def current_period(kind: str, now: datetime | None = None) -> Period:
    tz = ZoneInfo(get_settings().budget_timezone)
    now = (now or datetime.now(tz)).astimezone(tz)
    if kind == "day":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return Period(start.strftime("%Y-%m-%d"), start, start + timedelta(days=1))
    if kind == "month":
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        nxt = (start + timedelta(days=32)).replace(day=1)
        return Period(start.strftime("%Y-%m"), start, nxt)
    return Period("all", None, None)


def _ttl(period: Period) -> int:
    secs = period.seconds_to_reset()
    return int(secs + 7 * 86400) if secs is not None else 400 * 86400


def _keys(team_id: str, period: Period) -> list[str]:
    base = f"tomato:bud:{{{team_id}}}:{period.id}"
    return [f"{base}:inr", f"{base}:tok", f"{base}:resv", f"{base}:resvz"]


async def _seed_from_ledger(team_id: str, period: Period) -> None:
    """Rebuild a period's counters from the traces table (the durable ledger)."""
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        """
        select coalesce(sum(cost_inr), 0) as inr, coalesce(sum(total_tokens), 0) as tok
        from traces
        where team_id = $1::uuid and ($2::timestamptz is null or ts >= $2::timestamptz)
        """,
        team_id,
        period.starts_at,
    )
    keys = _keys(team_id, period)
    redis = await redis_client.get()
    ttl = _ttl(period)
    async with redis.pipeline(transaction=False) as pipe:
        pipe.set(keys[0], int(round(float(row["inr"]) * MICRO)), nx=True, ex=ttl)
        pipe.set(keys[1], int(row["tok"]), nx=True, ex=ttl)
        await pipe.execute()


# --- reserve / settle --------------------------------------------------------------------


@dataclass
class Reservation:
    team_id: str
    period: Period
    request_id: str
    est_micro: int
    est_tokens: int
    enforced: bool  # False if Redis was unavailable (fail open): settle still tries


def _has_budget(p: Principal) -> bool:
    return p.budget_inr is not None or p.token_budget is not None


async def reserve(
    principal: Principal, request_id: str, est_cost_inr: float, est_tokens: int
) -> Reservation:
    """Admit the request against the team's budgets or raise a 429 APIError."""
    period = current_period(principal.budget_period)
    res = Reservation(
        principal.team_id,
        period,
        request_id,
        max(int(est_cost_inr * MICRO), 1),
        max(est_tokens, 1),
        enforced=False,
    )
    if not _has_budget(principal):
        return res  # nothing to enforce; settle() still tracks usage
    s = get_settings()
    budget_micro = int(principal.budget_inr * MICRO) if principal.budget_inr is not None else -1
    token_budget = principal.token_budget if principal.token_budget is not None else -1
    args = [
        time.time(),
        budget_micro,
        token_budget,
        res.est_micro,
        res.est_tokens,
        request_id,
        s.budget_reservation_ttl_s,
        _ttl(period),
    ]
    try:
        out = await _run("reserve", RESERVE_LUA, _keys(principal.team_id, period), args)
        if int(out[0]) == -1:  # counters missing for this period: rebuild from the ledger
            await _seed_from_ledger(principal.team_id, period)
            out = await _run("reserve", RESERVE_LUA, _keys(principal.team_id, period), args)
    except Exception as e:  # noqa: BLE001
        log.warning("budget check unavailable (%s): failing open", type(e).__name__)
        return res
    admitted, which, used, reserved = int(out[0]), _s(out[1]), int(_s(out[2])), int(_s(out[3]))
    if admitted != 1:
        label = {"day": "today", "month": "this month", "total": "in total"}[
            principal.budget_period
        ]
        resets = f" Resets {period.resets_at:%Y-%m-%d %H:%M} IST." if period.resets_at else ""
        if which == "inr":
            msg = (
                f"Team budget exhausted: spent ₹{used / MICRO:.4f} of "
                f"₹{principal.budget_inr:.4f} {label}"
                + (f" (₹{reserved / MICRO:.4f} held by in-flight requests)" if reserved else "")
                + f".{resets}"
            )
            raise budget_exceeded(msg, "budget_exceeded", period.seconds_to_reset())
        msg = (
            f"Team token budget exhausted: used {used:,} of {principal.token_budget:,} "
            f"tokens {label}"
            + (f" ({reserved:,} held by in-flight requests)" if reserved else "")
            + f".{resets}"
        )
        raise budget_exceeded(msg, "token_budget_exceeded", period.seconds_to_reset())
    res.enforced = True
    return res


async def settle(res: Reservation, cost_inr: float, tokens: int) -> None:
    """Replace the reservation with actual usage. Never raises."""
    keys = _keys(res.team_id, res.period)
    args = [res.request_id, int(round(cost_inr * MICRO)), max(int(tokens), 0), _ttl(res.period)]
    try:
        if int(await _run("settle", SETTLE_LUA, keys, args)) == 0:
            # Counters missing (first request of the period, or budget-less team so far):
            # rebuild from the ledger, then add this request.
            await _seed_from_ledger(res.team_id, res.period)
            await _run("settle", SETTLE_LUA, keys, args)
    except Exception as e:  # noqa: BLE001
        log.warning("budget settle failed for %s (%s)", res.request_id, type(e).__name__)


async def usage(principal_like: dict) -> dict:
    """Current-period usage for a team (control plane). principal_like holds team fields."""
    period = current_period(principal_like["budget_period"])
    keys = _keys(principal_like["team_id"], period)
    redis = await redis_client.get()
    if not await redis.exists(keys[0]):
        await _seed_from_ledger(principal_like["team_id"], period)
    live_ids = await redis.zrangebyscore(keys[3], time.time(), "+inf")  # unexpired only
    spent, toks, resv = await asyncio.gather(
        redis.get(keys[0]),
        redis.get(keys[1]),
        redis.hmget(keys[2], live_ids) if live_ids else asyncio.sleep(0, result=[]),
    )
    resv = [v for v in resv if v]
    rm = sum(int(v.split(":")[0]) for v in resv)
    rt = sum(int(v.split(":")[1]) for v in resv)
    budget = principal_like.get("budget_inr")
    token_budget = principal_like.get("token_budget")
    spent_inr = int(spent or 0) / MICRO
    return {
        "period": principal_like["budget_period"],
        "period_id": period.id,
        "resets_at": period.resets_at.isoformat() if period.resets_at else None,
        "spent_inr": round(spent_inr, 6),
        "reserved_inr": round(rm / MICRO, 6),
        "budget_inr": budget,
        "remaining_inr": round(budget - spent_inr, 6) if budget is not None else None,
        "tokens": int(toks or 0),
        "reserved_tokens": rt,
        "token_budget": token_budget,
        "remaining_tokens": token_budget - int(toks or 0) if token_budget is not None else None,
        "in_flight": len(resv),
    }
