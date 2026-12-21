"""Apply migrations/*.sql in order. Idempotent: tracks applied files in schema_migrations.

Usage: uv run python scripts/migrate.py [DATABASE_URL]
"""

import asyncio
import sys
from pathlib import Path

import asyncpg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomato.config import get_settings  # noqa: E402

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


async def migrate(dsn: str) -> list[str]:
    conn = await asyncpg.connect(dsn, statement_cache_size=0)
    applied_now: list[str] = []
    try:
        # Serialize concurrent migrators (e.g. two deploys at once).
        await conn.execute("select pg_advisory_lock(727274)")
        await conn.execute(
            "create table if not exists schema_migrations ("
            " filename text primary key, applied_at timestamptz not null default now())"
        )
        done = {r["filename"] for r in await conn.fetch("select filename from schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            async with conn.transaction():
                await conn.execute(path.read_text())
                await conn.execute(
                    "insert into schema_migrations (filename) values ($1)", path.name
                )
            applied_now.append(path.name)
    finally:
        await conn.execute("select pg_advisory_unlock(727274)")
        await conn.close()
    return applied_now


if __name__ == "__main__":
    dsn = sys.argv[1] if len(sys.argv) > 1 else get_settings().database_url
    applied = asyncio.run(migrate(dsn))
    print("applied:", ", ".join(applied) if applied else "nothing (up to date)")
