# Tomato AI Platform

Live: https://tomato-ai-gateway-onjx.onrender.com (dashboard `/admin`, refund agent `/agent`)

An internal AI gateway: an OpenAI-compatible API with routing, fallbacks, budgets, caching,
guardrails, a prompt registry, evals and tracing. See [PLAN.md](PLAN.md) for architecture and progress.

## Local development

Needs `uv`, Homebrew `postgresql@18` + `pgvector`, and a local Redis.

```bash
cp .env.example .env          # then fill in provider keys
./scripts/dev_db.sh start     # project-local Postgres on :5433 (data in .localdb/)
uv run python scripts/migrate.py
./scripts/dev.sh              # gateway :8000, control :8001, worker :8002, agent :8003
```

Docker alternative: `docker compose up -d` (see the comment in `docker-compose.yml`).

## Deploy (Render + Neon)

Production runs on Render's free plan in Singapore, next to the Neon database: one web service
(`tomato.combined`: gateway, control plane, worker and refund agent behind one origin, plus the
background jobs) and a free Key Value (Redis-compatible). See `render.yaml`.

```bash
uv run python scripts/deploy_env.py init      # creates .env.production.local (gitignored)
# Neon: `neon init --agent claude-code --org-id <org> --project-id <project> --no-config`, then move
#       DATABASE_URL / DATABASE_URL_UNPOOLED into .env.production.local (DATABASE_URL_DIRECT)
TOMATO_ENV_FILE=.env.production.local uv run python scripts/migrate.py "<direct url>"
TOMATO_ENV_FILE=.env.production.local uv run python scripts/setup_agent.py
# Render: New -> Blueprint -> this repo; paste the `sync: false` values from .env.production.local
uv run python scripts/smoke_test.py https://<service>.onrender.com   # grader-style end-to-end checks
```

The Vercel setup (`vercel.json`, `api/*.py`) still works for hosts that run each service as a
serverless function; there the GitHub Actions cron does the background work.

Local single-process equivalent: `uv run uvicorn tomato.combined:app --port 8020`.

## Try it

```bash
KEY=$(curl -s -XPOST localhost:8000/api/eval/team -H 'content-type: application/json' -d '{}' | jq -r .api_key)
curl -N localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'X-Tomato-Chaos: fail-provider=mock' -H 'content-type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

Or use any OpenAI SDK with `base_url="http://localhost:8000/v1"`.

## Routing and resilience

- `model`: a model id (`groq/openai/gpt-oss-120b`) is tried first; `cheapest` / `fastest` / `quality`
  (`best`) pick a policy; a route name uses that route; anything else (e.g. `auto`) uses the team policy.
- `X-Tomato-Route: <name>` forces a route. Routes: `PUT /api/control/routes`
  `{"name", "policy": "cheapest|fastest|quality|ordered", "models": [...], "team_id"?}`.
- Responses carry `X-Tomato-Model`, `X-Tomato-Provider`, `X-Tomato-Policy`, `X-Tomato-Fallbacks`.
- Breakers: `GET /api/control/breakers`, `POST /api/control/breakers/reset` (admin).

## Rate limits and budgets

- Per key: `rpm` requests in any 60 s window. Over it: `429` `rate_limit_error` / `rate_limit_exceeded`
  with `Retry-After`; every response carries `x-ratelimit-limit/remaining/reset-requests`.
- Per team: `budget_inr` and/or `token_budget` per `day` | `month` | `total` (IST). Exhausted: `429`
  `insufficient_quota` / `budget_exceeded` (or `token_budget_exceeded`) with spend, limit and reset time.
- Spend uses provider-reported token counts (and OpenRouter's reported cost when present).
- Admin: `POST /api/control/teams`, `PATCH /api/control/teams/{id}`, `GET /api/control/teams/{id}/usage`,
  `POST /api/control/teams/{id}/keys`, `PATCH /api/control/keys/{id}` (rpm), `POST /api/control/keys/{id}/revoke`.
  Changes reach every gateway instance within `AUTH_CACHE_TTL_S` (30 s).

## Guardrails

- **PII**: phone, email, Aadhaar, PAN (incl. Devanagari digits) are replaced with placeholders such as
  `[PHONE_1]` before any provider call and in all traces; the client's response gets the real values back
  (content, streamed text and tool-call arguments). `PII_RESTORE_RESPONSES=false` keeps placeholders.
- **Blocked topics** (`blocked_topics` per team): keyword stems first, then a small classifier model.
  Blocked requests get `400` `content_policy_violation` and never reach a provider.
- **Structured output**: with `response_format` `json_schema` / `json_object` the reply is validated; one
  automatic repair call on failure; `502` `json_schema_validation_failed` if still invalid.

## Semantic cache

- Per team, on by default (`cache_enabled`, `cache_threshold` 0.95, `cache_ttl_seconds` 3600 via
  `PATCH /api/control/teams/{id}`). Exact repeats are served from Redis; rephrasings via pgvector similarity.
- Responses carry `X-Tomato-Cache` (`hit_exact`, `hit_semantic`, `miss_*`, `skip_header`, ...) and, on hits,
  `X-Tomato-Cache-Similarity`. Request header `X-Tomato-Cache: skip | refresh`.
- Hits are charged to the team at the original cost (`CACHE_HIT_CHARGE_FRACTION`, default 1.0) so budgets
  behave the same with or without the cache; the provider spend avoided shows as "saved" on the dashboard.
- Admin: `GET /api/control/cache` (entries/hits per team), `DELETE /api/control/cache?team_id=` (purge).
- Local dev: Postgres 18 + pgvector (`./scripts/dev_db.sh start`); tests use an offline embedder.

## Prompt registry and evals

- Use a prompt: `{"prompt": {"id": "refund-decider", "variables": {...}}, "model": "auto"}` (optionally
  `"version": 2` or `"label": "staging"`, plus extra `messages`). Responses carry `X-Tomato-Prompt: name@vN`.
- Manage: `POST /api/control/prompts`, `POST /api/control/prompts/{id}/versions` (immutable),
  `POST /api/control/prompts/{id}/labels` `{"label": "production", "version": 2}` = promote / roll back,
  live everywhere within 5 s, no deploy.
- Evals: `POST /api/control/datasets` (cases + scorer), `POST /api/control/evals/runs`
  `{"dataset_id", "prompt_id", "versions": [1, 2], "models": [...]}`; results at
  `GET /api/control/evals/runs/{id}` (accuracy, pass rate, p50/p95, ₹) and in the UI at `/admin/prompts`.
  Runs advance via `/internal/evals/tick` (cron), while being viewed, or `scripts/run_evals.py` locally.

## Reference refund agent

- `uv run python scripts/setup_agent.py` once: creates the `support` team, appends `AGENT_API_KEY` to `.env`,
  registers the `refund-agent` prompt, seeds the mock orders (re-seed: `--reset-data-only`).
- Chat UI at `/agent` (demo scenario buttons); API `POST /agent/api/chat {"message", "conversation_id"?}`.
- It uses only the gateway (OpenAI SDK, support team key). Every model call carries
  `X-Tomato-Session: agent:<conversation>`; each reply links to `/admin?session=...` with its traces.
- Money is decided in code: `request_refund` applies the policy and executes it atomically; a reply that claims
  a refund no tool made is sent back to the model.

## Observability

- Every chat request emits a trace after its last byte; `X-Tomato-Session: <id>` groups an agent run.
- Dashboard: `/admin` (sign in with `ADMIN_TOKEN`). API: `/api/control/metrics?window=1h|24h|7d&team_id=`,
  `/api/control/traces?session_id=&status=`, `/api/control/traces/{request_id}` (Bearer `ADMIN_TOKEN`).
- Traces reach Postgres via `/internal/traces/drain` (Bearer `WORKER_SECRET`), called by the
  `drain-traces` GitHub Actions cron (set repo secrets `TOMATO_URL`, `WORKER_SECRET`) and by the dashboard
  before each read.

## Tests

```bash
uv run pytest                                      # hermetic: mock providers, no keys needed
RUN_LIVE=1 uv run pytest tests/test_live.py -v     # real providers from .env (uses quota)
```

## Test hooks (enabled with `ENABLE_EVAL_HOOKS=true`)

- `POST /api/eval/team` `{"rpm", "budget_inr", "blocked_topics"}` (all optional) → `{"api_key"}`
- `GET /api/eval/providers` → `{"providers": [...]}`: names accepted by `X-Tomato-Chaos: fail-provider=<name>`
- Unknown model names (e.g. `"auto"`) route by the team's policy.
