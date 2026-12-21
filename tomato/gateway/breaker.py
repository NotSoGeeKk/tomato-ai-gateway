"""Per-provider circuit breaker, shared by every gateway instance through Redis.

States
  closed     normal. Opens when, over the rolling window (3 x 10 s buckets), there were
             >= CB_MIN_REQUESTS calls and >= CB_FAILURE_RATE failed, or after
             CB_CONSECUTIVE_FAILURES failures in a row (catches a hard outage at low traffic).
  open       calls are skipped (no request is sent) until `open_until`.
  half_open  after the cooldown, up to CB_HALF_OPEN_PROBES real requests go through as
             probes. CB_PROBES_TO_CLOSE successes -> closed (window reset). Any probe
             failure -> open again with the cooldown doubled (capped at CB_MAX_COOLDOWN_S).

What counts as a failure: 429, 5xx, timeouts, connection errors, our key/model rejected
(401/403/404), and chaos-injected failures (configurable). A 400 is the client's fault and
does not count.

Cost on the hot path: each instance caches every provider's state for CB_STATE_CACHE_S
(one HGETALL). A closed breaker therefore costs no Redis call; an open one is skipped
locally. Only open-past-cooldown / half-open checks run a Lua script, which atomically
hands out probe slots. Successes are recorded after the response is sent; failures are
recorded when they happen. Every Redis call is time-boxed and fails OPEN: if Redis is
down, the breaker behaves as closed and the gateway keeps serving.

Live latency (EWMA of time-to-first-byte per model) rides on the success record and
feeds the "fastest" policy.
"""

import asyncio
import logging
import time
from dataclasses import dataclass

from redis.exceptions import NoScriptError

from tomato.config import get_settings
from tomato.resources import redis_client

log = logging.getLogger("tomato.breaker")

# hash: provider -> "state|open_until|cooldown|consec|probes|probe_ts|half_ok"
STATES_KEY = "tomato:cb:states"
LATENCY_KEY = "tomato:lat:ewma"  # hash: model id -> EWMA first-byte ms


def buckets_key(provider: str) -> str:
    return f"tomato:cb:b:{provider}"


_PARSE = """
local function parse(raw, base_cooldown)
  local st, ou, cd, consec, probes, pts, hok = 'closed', 0, base_cooldown, 0, 0, 0, 0
  if raw then
    local f = {}
    for v in string.gmatch(raw, '([^|]+)') do f[#f + 1] = v end
    st = f[1]; ou = tonumber(f[2]); cd = tonumber(f[3]); consec = tonumber(f[4])
    probes = tonumber(f[5]); pts = tonumber(f[6]); hok = tonumber(f[7])
  end
  return st, ou, cd, consec, probes, pts, hok
end
local function fmt(st, ou, cd, consec, probes, pts, hok)
  return table.concat({st, tostring(ou), tostring(cd), tostring(consec), tostring(probes),
                       tostring(pts), tostring(hok)}, '|')
end
"""

# KEYS: states, buckets(provider), latency
# ARGV: provider, ok, now, bucket_s, n_buckets, min_req, fail_rate, consec_limit,
#       base_cooldown, max_cooldown, probes_to_close, was_probe, model_id, latency_ms, alpha
RECORD_LUA = (
    _PARSE
    + """
local p = ARGV[1]
local ok = ARGV[2] == '1'
local now = tonumber(ARGV[3])
local bs, nb = tonumber(ARGV[4]), tonumber(ARGV[5])
local min_req, rate, climit = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8])
local base, maxc, to_close = tonumber(ARGV[9]), tonumber(ARGV[10]), tonumber(ARGV[11])
local was_probe = ARGV[12] == '1'

if ok and ARGV[13] ~= '' and ARGV[14] ~= '' then
  local x, a = tonumber(ARGV[14]), tonumber(ARGV[15])
  local old = tonumber(redis.call('HGET', KEYS[3], ARGV[13]))
  local v = x
  if old then v = old * (1 - a) + x * a end
  redis.call('HSET', KEYS[3], ARGV[13], string.format('%.2f', v))
end

local st, ou, cd, consec, probes, pts, hok = parse(redis.call('HGET', KEYS[1], p), base)
local b = math.floor(now / bs)
redis.call('HINCRBY', KEYS[2], (ok and 's:' or 'f:') .. b, 1)
redis.call('EXPIRE', KEYS[2], bs * (nb + 2))
if was_probe and probes > 0 then probes = probes - 1 end

if st == 'half_open' then
  if ok then
    hok = hok + 1
    if hok >= to_close then
      st, consec, probes, hok, cd = 'closed', 0, 0, 0, base
      redis.call('DEL', KEYS[2])
    end
  else
    cd = math.min(cd * 2, maxc)
    st, ou, probes, hok = 'open', now + cd, 0, 0
    redis.call('DEL', KEYS[2])
  end
elseif st == 'closed' then
  if ok then
    consec = 0
  else
    consec = consec + 1
    local s, f = 0, 0
    for i = 0, nb - 1 do
      s = s + (tonumber(redis.call('HGET', KEYS[2], 's:' .. (b - i))) or 0)
      f = f + (tonumber(redis.call('HGET', KEYS[2], 'f:' .. (b - i))) or 0)
    end
    if consec >= climit or (s + f >= min_req and f / (s + f) >= rate) then
      st, ou, cd, consec = 'open', now + base, base, 0
      redis.call('DEL', KEYS[2])
    end
  end
end
-- state 'open': a late result from a call that started before the breaker opened;
-- it is counted in the bucket but cannot change the state.

redis.call('HSET', KEYS[1], p, fmt(st, ou, cd, consec, probes, pts, hok))
return st
"""
)

# KEYS: states   ARGV: provider, now, max_probes, lease_s, base_cooldown
# Returns {decision, is_probe}: decision in closed|open|half_open|half_open_full
ALLOW_LUA = (
    _PARSE
    + """
local p, now = ARGV[1], tonumber(ARGV[2])
local maxp, lease, base = tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5])
local raw = redis.call('HGET', KEYS[1], p)
if not raw then return {'closed', 0} end
local st, ou, cd, consec, probes, pts, hok = parse(raw, base)
if st == 'closed' then return {'closed', 0} end
if st == 'open' then
  if now < ou then return {'open', 0} end
  st, probes, hok, pts = 'half_open', 0, 0, now
end
if probes > 0 and now - pts > lease then probes = 0 end
if probes >= maxp then
  redis.call('HSET', KEYS[1], p, fmt(st, ou, cd, consec, probes, pts, hok))
  return {'half_open_full', 0}
end
probes, pts = probes + 1, now
redis.call('HSET', KEYS[1], p, fmt(st, ou, cd, consec, probes, pts, hok))
return {'half_open', 1}
"""
)


@dataclass(frozen=True)
class ProviderState:
    state: str = "closed"
    open_until: float = 0.0
    cooldown: float = 0.0

    @classmethod
    def parse(cls, raw: str | None) -> "ProviderState":
        if not raw:
            return cls()
        f = raw.split("|")
        return cls(state=f[0], open_until=float(f[1]), cooldown=float(f[2]))


@dataclass(frozen=True)
class Admission:
    allowed: bool
    probe: bool = False
    state: str = "closed"


class _Snapshot:
    """This instance's cached view of breaker states and latency EWMAs."""

    def __init__(self) -> None:
        self.states: dict[str, ProviderState] = {}
        self.latency: dict[str, float] = {}
        self.fetched_at = float("-inf")
        self.lock: asyncio.Lock | None = None
        self.lock_loop: asyncio.AbstractEventLoop | None = None


_snap = _Snapshot()
_sha: dict[str, str] = {}


def _timeout() -> float:
    return get_settings().cb_redis_timeout_ms / 1000


async def _run(name: str, script: str, keys: list[str], args: list) -> object:
    redis = await redis_client.get()
    sha = _sha.get(name)
    try:
        if sha is None:
            raise NoScriptError("not loaded")
        return await redis.evalsha(sha, len(keys), *keys, *args)
    except NoScriptError:
        _sha[name] = await redis.script_load(script)
        return await redis.evalsha(_sha[name], len(keys), *keys, *args)


async def refresh(force: bool = False) -> None:
    """Reload all breaker states + latency EWMAs (2 commands, 1 round trip) if stale."""
    s = get_settings()
    now = time.monotonic()
    if not force and now - _snap.fetched_at < s.cb_state_cache_s:
        return
    loop = asyncio.get_running_loop()
    if _snap.lock is None or _snap.lock_loop is not loop:
        _snap.lock, _snap.lock_loop = asyncio.Lock(), loop
    async with _snap.lock:
        if not force and time.monotonic() - _snap.fetched_at < s.cb_state_cache_s:
            return
        try:
            redis = await redis_client.get()
            async with redis.pipeline(transaction=False) as pipe:
                pipe.hgetall(STATES_KEY)
                pipe.hgetall(LATENCY_KEY)
                states, latency = await asyncio.wait_for(pipe.execute(), timeout=_timeout())
            _snap.states = {p: ProviderState.parse(v) for p, v in states.items()}
            _snap.latency = {m: float(v) for m, v in latency.items()}
        except Exception as e:  # noqa: BLE001 - fail open: keep the last known view
            log.warning("breaker refresh failed: %s", type(e).__name__)
        _snap.fetched_at = time.monotonic()


async def admit(provider: str) -> Admission:
    """May we send a request to this provider right now?"""
    await refresh()
    cached = _snap.states.get(provider)
    if cached is None or cached.state == "closed":
        return Admission(True)
    now = time.time()
    if cached.state == "open" and now < cached.open_until:
        return Admission(False, state="open")
    s = get_settings()
    try:
        decision, probe = await asyncio.wait_for(
            _run(
                "allow",
                ALLOW_LUA,
                [STATES_KEY],
                [provider, now, s.cb_half_open_probes, s.cb_probe_lease_s, s.cb_cooldown_s],
            ),
            timeout=_timeout(),
        )
    except Exception as e:  # noqa: BLE001 - fail open
        log.warning("breaker admit failed for %s: %s", provider, type(e).__name__)
        return Admission(True)
    decision = decision.decode() if isinstance(decision, bytes) else decision
    if decision in ("open", "half_open_full"):
        return Admission(False, state=decision)
    if decision == "closed":
        _snap.states[provider] = ProviderState()
    return Admission(True, probe=bool(int(probe)), state=decision)


async def record(
    provider: str,
    ok: bool,
    *,
    probe: bool = False,
    model_id: str | None = None,
    latency_ms: float | None = None,
) -> str | None:
    """Report an outcome. Returns the provider's new state (None if Redis unavailable)."""
    s = get_settings()
    now = time.time()
    try:
        state = await asyncio.wait_for(
            _run(
                "record",
                RECORD_LUA,
                [STATES_KEY, buckets_key(provider), LATENCY_KEY],
                [
                    provider,
                    "1" if ok else "0",
                    now,
                    s.cb_bucket_s,
                    s.cb_window_buckets,
                    s.cb_min_requests,
                    s.cb_failure_rate,
                    s.cb_consecutive_failures,
                    s.cb_cooldown_s,
                    s.cb_max_cooldown_s,
                    s.cb_probes_to_close,
                    "1" if probe else "0",
                    model_id or "",
                    "" if latency_ms is None else f"{latency_ms:.2f}",
                    s.latency_ewma_alpha,
                ],
            ),
            timeout=_timeout(),
        )
    except Exception as e:  # noqa: BLE001 - fail open
        log.warning("breaker record failed for %s: %s", provider, type(e).__name__)
        return None
    state = state.decode() if isinstance(state, bytes) else state
    if state == "open":
        # Make this instance skip the provider immediately, without waiting for refresh.
        _snap.states[provider] = ProviderState("open", now + s.cb_cooldown_s, s.cb_cooldown_s)
        _snap.fetched_at = float("-inf")  # pick up the exact open_until on next admit
        log.warning("circuit OPEN for provider %s", provider)
    elif state == "closed" and provider in _snap.states:
        _snap.states[provider] = ProviderState()
    return state


def latency_ms(model_id: str) -> float | None:
    """Cached EWMA first-byte latency for a model (None if no data yet)."""
    return _snap.latency.get(model_id)


async def snapshot() -> dict[str, dict]:
    """Current state of every provider's breaker (fresh read; for dashboards and tests)."""
    await refresh(force=True)
    now = time.time()
    out = {}
    for p, st in _snap.states.items():
        state = st.state
        if state == "open" and now >= st.open_until:
            state = "half_open"  # will admit a probe on the next request
        out[p] = {
            "state": state,
            "open_for_s": round(max(st.open_until - now, 0), 1) if st.state == "open" else 0,
            "cooldown_s": st.cooldown,
        }
    return out


async def reset() -> None:
    """Forget all breaker state and latency stats (tests, admin action)."""
    redis = await redis_client.get()
    keys = [STATES_KEY, LATENCY_KEY]
    keys += [k async for k in redis.scan_iter(match="tomato:cb:b:*")]
    await redis.delete(*keys)
    _snap.states, _snap.latency, _snap.fetched_at = {}, {}, float("-inf")
