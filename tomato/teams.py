"""Team and key creation, shared by the eval hooks and the control plane."""

import uuid
from dataclasses import dataclass

from tomato.config import get_settings
from tomato.keys import display_prefix, generate_key, hash_key
from tomato.resources import pg_pool


@dataclass(frozen=True)
class CreatedTeam:
    team_id: str
    api_key: str


async def create_team_with_key(
    *,
    name: str | None = None,
    rpm: int | None = None,
    budget_inr: float | None = None,
    token_budget: int | None = None,
    blocked_topics: list[str] | None = None,
    routing_policy: str = "cheapest",
) -> CreatedTeam:
    key = generate_key()
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        team_id = await conn.fetchval(
            """
            insert into teams (name, routing_policy, budget_inr, token_budget, blocked_topics)
            values ($1, $2, $3, $4, $5) returning id
            """,
            name or f"team-{uuid.uuid4().hex[:10]}",
            routing_policy,
            budget_inr,
            token_budget,
            blocked_topics or [],
        )
        await conn.execute(
            "insert into api_keys (team_id, key_prefix, key_hash, rpm) values ($1, $2, $3, $4)",
            team_id,
            display_prefix(key),
            hash_key(key),
            rpm or get_settings().default_rpm,
        )
    return CreatedTeam(team_id=str(team_id), api_key=key)
