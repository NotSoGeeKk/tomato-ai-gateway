"""Decide which routing policy a request uses.

Precedence:
  1. `X-Tomato-Route: <name>` header      -> that route (unknown name = 400)
  2. `model` is a known model id          -> pinned first, team policy for fallbacks
  3. `model` is a policy alias            -> cheapest | fastest | quality (best)
  4. `model` is a route name              -> that route
  5. anything else (e.g. "auto")          -> the team's default policy

Routes are looked up per team (team routes override global ones) and cached in-process
for ROUTES_CACHE_S, so steady-state routing costs no database call.
"""

import time
from dataclasses import dataclass

from tomato.catalog import ModelSpec
from tomato.errors import invalid_request
from tomato.gateway.auth import Principal
from tomato.gateway.router import find_model
from tomato.resources import pg_pool

ROUTE_HEADER = "x-tomato-route"
ROUTES_CACHE_S = 15.0

POLICY_ALIASES = {
    "cheapest": "cheapest",
    "auto:cheapest": "cheapest",
    "fastest": "fastest",
    "auto:fastest": "fastest",
    "quality": "quality",
    "best": "quality",
    "best-quality": "quality",
    "auto:quality": "quality",
}


@dataclass(frozen=True)
class Route:
    name: str
    policy: str
    models: tuple[str, ...]
    team_scoped: bool


@dataclass(frozen=True)
class Resolution:
    policy: str
    route: str | None = None
    allow: tuple[str, ...] = ()
    source: str = "team_default"  # header_route | pinned_model | alias | route | team_default


_cache: dict[str, tuple[float, dict[str, Route]]] = {}


async def team_routes(team_id: str) -> dict[str, Route]:
    hit = _cache.get(team_id)
    now = time.monotonic()
    if hit and hit[0] > now:
        return hit[1]
    pool = await pg_pool.get()
    rows = await pool.fetch(
        "select name, policy, models, team_id from routes"
        " where team_id = $1::uuid or team_id is null"
        " order by team_id nulls first",  # team rows last, so they override global ones
        team_id,
    )
    routes = {
        r["name"]: Route(r["name"], r["policy"], tuple(r["models"]), r["team_id"] is not None)
        for r in rows
    }
    _cache[team_id] = (now + ROUTES_CACHE_S, routes)
    return routes


def invalidate_routes() -> None:
    _cache.clear()


async def resolve(
    requested: str, header_route: str | None, principal: Principal, models: list[ModelSpec]
) -> Resolution:
    if header_route:
        route = (await team_routes(principal.team_id)).get(header_route.strip().lower())
        if route is None:
            raise invalid_request(f"Unknown route '{header_route}'.", "X-Tomato-Route")
        return Resolution(route.policy, route.name, route.models, "header_route")
    if find_model(requested, models) is not None:
        return Resolution(principal.routing_policy, source="pinned_model")
    alias = POLICY_ALIASES.get(requested.lower())
    if alias:
        return Resolution(alias, source="alias")
    if requested.lower() != "auto":
        route = (await team_routes(principal.team_id)).get(requested.lower())
        if route is not None:
            return Resolution(route.policy, route.name, route.models, "route")
    return Resolution(principal.routing_policy)
