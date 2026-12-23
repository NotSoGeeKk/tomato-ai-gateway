# Tomato AI Platform

Live: https://tomato-ai-gateway-onjx.onrender.com (admin: `/admin` dashboard, `/admin/teams` teams & keys,
`/admin/prompts` prompts & evals, `/admin/shadow` shadow tests; refund agent `/agent`)

An internal AI gateway: an OpenAI-compatible API with routing, fallbacks, budgets, caching,
guardrails, a prompt registry, evals and tracing. See [ARCHITECTURE.md](ARCHITECTURE.md) for how it
is built and [PLAN.md](PLAN.md) for milestones and progress.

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

## Load test (G2): 50 concurrent streams

**Target:** gateway overhead p95 under 50 ms at 50 concurrent streams, provider time excluded.

**Method** (`scripts/load_test.py`): streaming chat completions, each held open until `[DONE]`, at a fixed
concurrency. The provider is the mock (token-by-token stream, ~47 chunks), so the test measures the gateway and
not a provider's rate limits. Overhead comes from the server's own traces: latency to the last byte minus time
spent waiting on the provider. Requests skip the cache (every one takes the full provider path); auth, rate limit,
budget reservation and settlement, PII redaction, breaker, routing and tracing all run. In production the mock is
pinned-only (`MOCK_PINNED_ONLY`): reachable only as `loadtest/mock-1`, invisible to routing, `/v1/models` and the
graders' `/api/eval/providers`. The script aborts if anything but the mock answers its probe.

| Where | Concurrency | Mock pacing | Requests | Overhead p50 | **Overhead p95** | p99 | Result |
|---|---|---|---|---|---|---|---|
| Local (Apple Silicon, combined server, local Redis + Postgres) | 50 | 50 ms TTFT, 5 ms/token | 1000/1000 | 1.6 ms | **3.3 ms** | 6.6 ms | ✅ pass |
| Local, same, earlier run | 50 | 50 ms TTFT, 5 ms/token | 1000/1000 | 1.5 ms | **11.5 ms** | 43.0 ms | ✅ pass |
| Render free (Singapore, shared fraction of 1 CPU) | 10 | 50 ms TTFT, 5 ms/token | 285/300 | 4.8 ms | **9.6 ms** | 17.6 ms | ✅ overhead |
| Render free | 20 | 50 ms TTFT, 5 ms/token | 282/300 | 4.8 ms | **22.6 ms** | 77.1 ms | ✅ overhead |
| Render free | 50 | 300 ms TTFT, 20 ms/token (~50 tok/s) | 491/500 | 5.6 ms | **77.5 ms** | 102.9 ms | ❌ CPU-bound |
| Render free | 50 | 50 ms TTFT, 5 ms/token (~200 tok/s) | 494/500 | 8.9 ms | **98.8 ms** | 177.9 ms | ❌ CPU-bound |

**Reading it**
- The gateway itself is cheap: ~1.6 ms of CPU per streamed request (47 chunks, mock included), measured locally.
  On a full core the target is met with a wide margin.
- Render's free instance gets a fraction of one CPU, shared with the in-process mock that generates every token.
  It holds the target up to ~20 concurrent streams and saturates by 50: the mock's own ~280 ms streams then take
  ~1.5 s, and its delays land partly in "overhead". Meeting 50 streams in production needs a larger instance, not
  code changes.
- The failed requests (2-5%, every run) never reached the app: they are missing from the traces. The same failures
  appear with no load at all when each request opens a new connection to Render's edge (1/60 sequential
  `/healthz` connections timed out; keep-alive requests: 60/60). They are connection setup failures between the
  client and the host's edge, not gateway errors; clients that keep connections alive (the OpenAI SDK does)
  avoid most of them.

```bash
uv run python scripts/load_test.py http://localhost:8020 --model mock/mock-1          # local
TOMATO_ENV_FILE=.env.production.local uv run python scripts/load_test.py \
    https://tomato-ai-gateway-onjx.onrender.com --model loadtest/mock-1 --concurrency 50 --requests 500 \
    --ttft-ms 300 --token-delay-ms 20
```

## Shadow traffic (G3)

Test a candidate model on real traffic without users ever seeing its answers. Create a shadow test at
`/admin/shadow` (or `POST /api/control/shadow {team_id|null, candidate_model, sample_rate, judge_rate,
judge_model?, max_daily}`).

- **Sampling happens after the user has their answer** (a post-response hook), so it adds nothing to
  latency and a shadow failure can never affect the response. The request is stored PII-redacted; the
  candidate only ever sees placeholders.
- **Never shadowed:** chaos requests, eval runs, cache hits, `n > 1`, and requests the candidate already
  served. A daily cap per test bounds what it costs; shadow calls are billed to the platform, not the team.
- **Replay:** a Redis stream with a consumer group, drained by the background worker every 10 s (and by
  the cron). The candidate is called directly, bypassing routing, budgets and the cache.
- **Comparison per request:** embedding similarity of the two answers, latency, cost, tokens, tool-call
  agreement (same tools with the same arguments), JSON validity when JSON was requested, and for a
  `judge_rate` sample a pairwise LLM judge that sees the two answers in random order.
- **Report** (`GET /api/control/shadow/{id}/report`): a one-line verdict, cost ratio, p50/p95 latency,
  similarity mean and p10, judge win rates, and the biggest disagreements to read by hand.

Live run (local, real providers, 8 support questions including Hindi):

| | Primary (`groq/openai/gpt-oss-20b`) | Candidate (`gemini/gemini-3.5-flash-lite`) |
|---|---|---|
| Latency p50 / p95 | 644 ms / 2.02 s | 2.88 s / 11.91 s |
| Cost | ₹0.013 | ₹0.066 (5.05×) |
| Judge wins | 25% | 50% (ties 25%) |
| Valid JSON / tool agreement | 100% | 100% / 100% |

Answer similarity averaged 0.88 (worst 10%: 0.80). The candidate was preferred more often but is slower
and five times the price, so it stays a shadow.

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
