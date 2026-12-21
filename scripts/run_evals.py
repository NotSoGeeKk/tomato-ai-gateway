"""Drive queued eval runs to completion locally (production uses the worker endpoint).

Usage: uv run python scripts/run_evals.py [run_id]
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomato.evals.runner import tick  # noqa: E402


async def main(run_id: str | None) -> None:
    while True:
        stats = await tick(max_seconds=30, run_id=run_id)
        print(stats)
        if not stats["remaining"]:
            break
        if not stats["processed"]:
            await asyncio.sleep(2)  # rows are waiting out a retry delay


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
