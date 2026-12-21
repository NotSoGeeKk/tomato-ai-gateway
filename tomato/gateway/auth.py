"""Bearer-key auth with a two-level cache: in-process (per warm instance) -> Redis -> Postgres.

Revocations and team edits become visible within AUTH_CACHE_TTL_S; the control plane also
deletes the Redis entry on change, so in practice only the in-process copy can lag.
"""

import json
import time
from dataclasses import asdict, dataclass
from decimal import Decimal

from fastapi import Request

from tomato.config import get_settings
from tomato.errors import unauthorized
from tomato.keys import hash_key
from tomato.resources import pg_pool, redis_client


@dataclass(frozen=True)
class Principal:
    key_id: str
    team_id: str
    team_name: str
    rpm: int
    routing_policy: str
    budget_inr: float | None
    token_budget: int | None
    budget_period: str
    blocked_topics: tuple[str, ...]
    cache_enabled: bool
    cache_threshold: float
    cache_ttl_seconds: int


_local: dict[str, tuple[float, Principal]] = {}
_LOCAL_MAX = 10_000


def redis_auth_key(key_hash: str) -> str:
    return f"auth:{key_hash}"


async def _load_from_db(key_hash: str) -> Principal | None:
    pool = await pg_pool.get()
    row = await pool.fetchrow(
        """
        select k.id as key_id, k.rpm, t.id as team_id, t.name as team_name,
               t.routing_policy, t.budget_inr, t.token_budget, t.budget_period,
               t.blocked_topics, t.cache_enabled, t.cache_threshold, t.cache_ttl_seconds
        from api_keys k join teams t on t.id = k.team_id
        where k.key_hash = $1 and k.revoked_at is null
        """,
        key_hash,
    )
    if row is None:
        return None
    budget = row["budget_inr"]
    return Principal(
        key_id=str(row["key_id"]),
        team_id=str(row["team_id"]),
        team_name=row["team_name"],
        rpm=row["rpm"],
        routing_policy=row["routing_policy"],
        budget_inr=float(budget) if isinstance(budget, Decimal) else budget,
        token_budget=row["token_budget"],
        budget_period=row["budget_period"],
        blocked_topics=tuple(row["blocked_topics"] or ()),
        cache_enabled=row["cache_enabled"],
        cache_threshold=float(row["cache_threshold"]),
        cache_ttl_seconds=row["cache_ttl_seconds"],
    )


async def principal_for_key(key: str) -> Principal | None:
    ttl = get_settings().auth_cache_ttl_s
    key_hash = hash_key(key)
    now = time.monotonic()

    hit = _local.get(key_hash)
    if hit and hit[0] > now:
        return hit[1]

    principal: Principal | None = None
    redis = await redis_client.get()
    try:
        cached = await redis.get(redis_auth_key(key_hash))
        if cached:
            data = json.loads(cached)
            data["blocked_topics"] = tuple(data["blocked_topics"])
            principal = Principal(**data)
    except Exception:  # noqa: BLE001 - Redis down: fall through to Postgres
        principal = None

    if principal is None:
        principal = await _load_from_db(key_hash)
        if principal is None:
            return None
        try:
            await redis.set(redis_auth_key(key_hash), json.dumps(asdict(principal)), ex=ttl)
        except Exception:  # noqa: BLE001
            pass

    if len(_local) >= _LOCAL_MAX:
        _local.clear()
    _local[key_hash] = (now + ttl, principal)
    return principal


async def authenticate(request: Request) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise unauthorized("Missing API key. Send 'Authorization: Bearer <key>'.")
    principal = await principal_for_key(token.strip())
    if principal is None:
        raise unauthorized()
    return principal


def clear_local_cache() -> None:
    _local.clear()
