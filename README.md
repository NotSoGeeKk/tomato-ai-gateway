# Tomato AI Platform

An internal AI gateway: an OpenAI-compatible API with routing, fallbacks, budgets, caching,
guardrails, a prompt registry, evals and tracing. See [PLAN.md](PLAN.md) for architecture and progress.

## Local development

Needs `uv`, Postgres 16 binaries (Homebrew `postgresql@16`) and a local Redis.

```bash
cp .env.example .env          # then fill in provider keys
./scripts/dev_db.sh start     # project-local Postgres on :5433 (data in .localdb/)
uv run python scripts/migrate.py
./scripts/dev.sh              # gateway :8000, control plane :8001, worker :8002
```

Docker alternative: `docker compose up -d` (see the comment in `docker-compose.yml`).

## Try it

```bash
KEY=$(curl -s -XPOST localhost:8000/api/eval/team -H 'content-type: application/json' -d '{}' | jq -r .api_key)
curl -N localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'X-Tomato-Chaos: fail-provider=mock' -H 'content-type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

Or use any OpenAI SDK with `base_url="http://localhost:8000/v1"`.

## Tests

```bash
uv run pytest                                      # hermetic: mock providers, no keys needed
RUN_LIVE=1 uv run pytest tests/test_live.py -v     # real providers from .env (uses quota)
```

## Test hooks (enabled with `ENABLE_EVAL_HOOKS=true`)

- `POST /api/eval/team` `{"rpm", "budget_inr", "blocked_topics"}` (all optional) → `{"api_key"}`
- `GET /api/eval/providers` → `{"providers": [...]}`: names accepted by `X-Tomato-Chaos: fail-provider=<name>`
- Unknown model names (e.g. `"auto"`) route by the team's policy.
