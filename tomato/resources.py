"""Shared clients (Postgres pool, Redis, HTTP) that are safe on serverless.

Vercel may reuse a warm process across invocations, and tests run several event loops.
Async clients are bound to the loop that created them, so each resource is cached per
event loop and rebuilt lazily if the loop changes.
"""

import asyncio
from collections.abc import Awaitable, Callable

import asyncpg
import httpx
import redis.asyncio as aioredis

from tomato.config import get_settings


class LoopBound[T]:
    def __init__(
        self,
        factory: Callable[[], Awaitable[T]],
        closer: Callable[[T], Awaitable[None]],
    ) -> None:
        self._factory = factory
        self._closer = closer
        self._value: T | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    async def get(self) -> T:
        loop = asyncio.get_running_loop()
        if self._value is not None and self._loop is loop:
            return self._value
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        async with self._lock:
            if self._value is None or self._loop is not loop:
                self._value = await self._factory()
                self._loop = loop
            return self._value

    async def close(self) -> None:
        value, self._value, self._loop = self._value, None, None
        if value is not None:
            try:
                await self._closer(value)
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass


async def _make_pool() -> asyncpg.Pool:
    # statement_cache_size=0: required behind PgBouncer-style poolers (Neon pooled URLs).
    return await asyncpg.create_pool(
        get_settings().database_url,
        min_size=0,
        max_size=5,
        statement_cache_size=0,
        command_timeout=10,
        # Idle connections are closed after a minute, so an idle app never holds the
        # database awake (Neon scales to zero after 5 minutes without activity).
        max_inactive_connection_lifetime=60,
    )


async def _make_redis() -> aioredis.Redis:
    s = get_settings()
    pool = aioredis.BlockingConnectionPool.from_url(
        s.redis_url,
        max_connections=s.redis_max_connections,
        timeout=2,  # wait up to 2 s for a free connection under a burst
        decode_responses=True,
        socket_timeout=2,
        socket_connect_timeout=2,
        health_check_interval=30,
    )
    return aioredis.Redis(connection_pool=pool)


async def _make_http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )


pg_pool: LoopBound[asyncpg.Pool] = LoopBound(_make_pool, lambda p: p.close())
redis_client: LoopBound[aioredis.Redis] = LoopBound(_make_redis, lambda r: r.aclose())
http_client: LoopBound[httpx.AsyncClient] = LoopBound(_make_http, lambda c: c.aclose())


async def close_all() -> None:
    for res in (pg_pool, redis_client, http_client):
        await res.close()
