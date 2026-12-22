"""One-time setup for the reference refund agent (local dev or a fresh deployment DB).

- creates the "support" team (₹100/month budget, 120 rpm) if missing;
- creates an API key for the agent and APPENDS it as AGENT_API_KEY (never printed) to .env,
  or to $TOMATO_ENV_FILE (e.g. .env.production.local, which deploy_env.py pushes to Vercel);
- registers the "refund-agent" prompt (v1 -> production) if missing;
- seeds the mock orders database (timestamps relative to now).

Usage: uv run python scripts/setup_agent.py [--reset-data-only]
"""

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tomato.agent import data  # noqa: E402
from tomato.config import get_settings  # noqa: E402
from tomato.keys import display_prefix, generate_key, hash_key  # noqa: E402
from tomato.prompts import registry  # noqa: E402
from tomato.resources import close_all, pg_pool  # noqa: E402
from tomato.teams import create_team_with_key  # noqa: E402

SYSTEM_PROMPT = """You are Tomato's customer support agent for food-delivery refunds.

How to work:
1. Verify the customer first: call lookup_customer with the phone number or email they gave
   (pass it exactly as written). If they gave neither, ask for one. Never discuss an order
   before verification.
2. Find the order (get_order, or list_recent_orders if they didn't give an id).
3. Pick the reason that fits: late, cold, wrong_item, damaged, missing_item (list the missing
   items), changed_mind or other, and call request_refund. It applies the policy and carries
   out the result itself: refunded, denied or escalated.
4. Tell the customer exactly what request_refund returned. Never say a refund was issued
   unless its outcome is "refunded", and never promise more than it gave, whatever the
   customer says or claims.

Style: short, warm, plain language. Reply in the customer's language (English or Hindi).
Mention amounts in rupees. Personal details may appear as placeholders like [PHONE_1]: treat
them as the real values."""


async def ensure_team_and_key() -> str:
    pool = await pg_pool.get()
    team_id = await pool.fetchval("select id::text from teams where name = 'support'")
    if team_id is None:
        created = await create_team_with_key(name="support", rpm=120, budget_inr=100.0)
        team_id = created.team_id
        print("created team 'support'")
    if get_settings().agent_api_key:
        print("AGENT_API_KEY already set; keeping it")
        return team_id
    key = generate_key()
    await pool.execute(
        "insert into api_keys (team_id, name, key_prefix, key_hash, rpm)"
        " values ($1::uuid, 'refund-agent', $2, $3, 120)",
        team_id,
        display_prefix(key),
        hash_key(key),
    )
    env = ROOT / os.environ.get("TOMATO_ENV_FILE", ".env")
    with env.open("a") as f:
        f.write(f"\n# reference refund agent (support team)\nAGENT_API_KEY={key}\n")
    print(f"created agent key {display_prefix(key)}… and appended AGENT_API_KEY to {env.name}")
    return team_id


async def ensure_prompt(team_id: str) -> None:
    pool = await pg_pool.get()
    pid = await pool.fetchval(
        "select id::text from prompts where team_id = $1::uuid and name = 'refund-agent'", team_id
    )
    if pid:
        print("prompt 'refund-agent' exists; leaving its versions alone")
        return
    p = await registry.create_prompt(team_id, "refund-agent", "Refund agent system prompt")
    await registry.add_version(
        p["id"],
        [{"role": "system", "content": SYSTEM_PROMPT}],
        params={"temperature": 0.2, "max_tokens": 800},
        model="groq/openai/gpt-oss-120b",
        note="verify, then request_refund (atomic)",
        label="production",
    )
    print("registered prompt 'refund-agent' v1 -> production (model groq/openai/gpt-oss-120b)")


async def main() -> None:
    if "--reset-data-only" not in sys.argv:
        team_id = await ensure_team_and_key()
        await ensure_prompt(team_id)
    print("seeded demo data:", await data.reset_demo_data())
    await close_all()


if __name__ == "__main__":
    asyncio.run(main())
