#!/usr/bin/env bash
# Local dev: each service runs as its own process, like separate Vercel functions.
#   gateway  :8000   control-plane :8001   worker :8002   refund agent :8003
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/dev_db.sh start
uv run python scripts/migrate.py
trap 'kill 0' EXIT
uv run uvicorn tomato.gateway.app:app --port 8000 --reload &
uv run uvicorn tomato.control.app:app --port 8001 --reload &
uv run uvicorn tomato.worker.app:app --port 8002 --reload &
uv run uvicorn tomato.agent.app:app --port 8003 --reload &
wait
