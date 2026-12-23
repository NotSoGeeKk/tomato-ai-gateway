# Architecture

Tomato's internal AI platform: an OpenAI-compatible gateway that every team calls instead of a model
provider, plus the control plane, background workers and a reference agent around it.

## System at a glance

```mermaid
flowchart LR
    subgraph Clients
        T[Team apps / OpenAI SDK]
        A[Refund agent<br>/agent]
        U[Admin UI<br>/admin]
    end
    subgraph "One process (tomato.combined)"
        G[Gateway<br>/v1/*]
        C[Control plane<br>/api/control/*]
        W[Worker<br>/internal/*]
        J[Background jobs<br>drain · evals · shadow · sweep · keep-alive]
    end
    subgraph Providers
        GR[Groq]
        OR[OpenRouter]
        GE[Gemini]
    end
    R[(Redis / Valkey<br>limits · budgets · breakers<br>exact cache · queues)]
    P[(Postgres + pgvector<br>teams · keys · traces · cache<br>prompts · evals · shadow)]

    T --> G
    A --> G
    U --> C
    G --> GR & OR & GE
    G <--> R
    G <--> P
    C <--> P
    C <--> R
    J --> W
    W <--> R
    W --> P
```

| Service | Paths | Responsibility |
|---|---|---|
| Gateway (data plane) | `/v1/*`, `/api/eval/*` | Auth, limits, guardrails, cache, routing, fallbacks, budgets, streaming, traces |
| Control plane | `/api/control/*`, `/admin/*` | Teams, keys, budgets, routes, prompts, evals, shadow tests, metrics; admin UI |
| Worker | `/internal/*` (secret) | Trace drain, eval execution, shadow replay, cache sweep |
| Refund agent | `/agent`, `/agent/*` | Reference agent built on the OpenAI SDK, calling the gateway like any team |

All four are separate FastAPI apps in one Python package (`tomato/`). They can be deployed as separate
serverless functions (`vercel.json`) or, as in production, as one long-running process
(`tomato/combined.py`) that routes by path the same way and also runs the background jobs.

## The request path

`POST /v1/chat/completions` (`tomato/gateway/chat.py`), in order:

1. **Authenticate** the `Authorization: Bearer` key (hashed at rest) and **rate-limit** it: exact sliding
   window per key in Redis, OpenAI-style 429 with `x-ratelimit-*` headers.
2. **Validate** the body; render a **registered prompt** if the request names one (`prompt` field).
3. **Guardrails, inbound:** PII (phone, email, Aadhaar with Verhoeff check, PAN, Devanagari digits and
   Hindi keywords) is replaced with placeholders such as `[PHONE_1]` before anything leaves the gateway:
   providers, the topic classifier, traces and the cache only see placeholders. Then **blocked topics**:
   keyword stems first, a small classifier model only for teams that have topics.
4. **Cache:** exact layer in Redis (~3 ms), then the semantic layer in pgvector (details below).
5. **Route:** an explicit `provider/model`, a named route (`model` or `X-Tomato-Route`), or a policy for
   `"auto"` and unknown models: `cheapest` (blended price), `fastest` (live EWMA of time to first byte)
   or `quality` (static rank).
6. **Budget:** reserve the worst-case cost in integer micro-rupees before calling, settle to the real cost
   after, so a burst of parallel requests cannot overspend. Daily, monthly or total periods, in IST.
7. **Attempt loop** over the candidate list:
   - `X-Tomato-Chaos: fail-provider=<name>` fails that provider on purpose;
   - providers with an open circuit breaker are skipped without a call;
   - 5xx, timeouts and connection errors get one retry with exponential backoff and jitter
     (honouring `Retry-After`); 429 moves straight to the next provider;
   - separate timeouts for time to first byte, idle stream and the whole request.
8. **Respond:** JSON-schema check with one repair attempt if `response_format` asked for a schema, PII
   placeholders restored (also inside streamed chunks and tool-call arguments), stream to the client.
9. **After the last byte** (never on the hot path): settle usage, store in the cache, queue the trace,
   maybe sample for shadow testing. These hooks run concurrently and are timed separately.

Gateway overhead (time not spent waiting for the provider) is measured on every request and reported in
traces and the load test.

## Resilience: circuit breaker

One breaker per provider, state in Redis so every instance agrees, updated by a Lua script in one round
trip. Each instance caches the state for 2 s, so a closed breaker costs no Redis call.

- **Opens** at ≥ 50 % failures over 30 s with ≥ 10 calls, or 5 failures in a row.
- **Open:** skipped without a call. After 30 s, **half-open:** up to 3 concurrent probes; 2 successes
  close it, a failed probe reopens it with the cooldown doubled (max 5 min).
- **Counts** 429, 5xx, timeouts, connection errors, 401/404 and chaos failures; never 400s.
- **Fails open:** if Redis is down, or every provider is open, requests are still attempted rather than
  rejected on breaker state alone.

## Semantic cache

- **Scope:** an answer is only reused within one team and an identical context: model or route, every
  earlier message (including tool results), tools, output format and sampling settings. Only the last user
  message is compared by meaning (gemini-embedding-001 at 768 dimensions, cosine ≥ 0.95 by default,
  configurable per team).
- **Entity guard:** numbers, ids, PII placeholders, names and negation must match exactly, so
  "order 4521" never gets the answer for "order 4522" even though they are 0.93 similar.
- **Never cached:** tool calls, truncated, failed or schema-invalid answers, temperature > 0.5, chaos
  requests. Stored redacted, so an answer computed for `[PHONE_1]` is valid for any phone number.
- **Billing:** hits are charged through budgets at the original cost; the saving is reported.
- Any cache error is treated as a miss.

## Prompt registry and evals

- **Prompts:** immutable versions with `{{variables}}`, default model and parameters, and labels such as
  `production`. Promoting moves a label (audited, live within 5 s); rollback is promoting the old version.
- **Evals:** datasets of cases with scorers (exact, contains, regex, json_match, LLM judge). A run is
  versions × models × cases, executed through the gateway with the provider pinned, fallback off and the
  cache skipped. Results are a Postgres work queue claimed with `FOR UPDATE SKIP LOCKED`, so any number of
  workers can share it; transient errors are retried. The summary gives accuracy, p50/p95 latency, cost
  and the best combination, with one-click promote in the UI.

## Observability: the trace pipeline

Every request produces one trace: route, model, provider, tokens, cost, latency, time to first byte,
gateway overhead, fallbacks, chaos, cache outcome and session (`X-Tomato-Session` groups an agent run).

```
gateway ── XADD (after last byte, 200 ms cap) ──▶ Redis stream ── consumer group ──▶ Postgres
                                                        ▲
                         worker drain (every 5 s, cron backup, dashboard drain-on-read)
```

The drain is idempotent and reclaims entries from a crashed consumer (`XAUTOCLAIM`). If Redis is
unavailable the trace is dropped and counted, never blocking the response. The dashboard (`/admin`) shows
p50/p95, error rate, spend by team, provider health including hidden fallback failures, and a trace
explorer.

## Reference agent (refund agent)

A separate service with its own schema and fictional seed data. It uses the official OpenAI SDK pointed at
the gateway with the support team's key, and takes its system prompt and model from the prompt registry
(`refund-agent@production`). Tools: `lookup_customer`, `list_recent_orders`, `get_order`,
`request_refund`, `escalate_to_human`.

- **Policy is code, not prompt:** refund eligibility, limits and ownership checks run inside the tool;
  `request_refund` is atomic, so a refund cannot be issued twice.
- **Truthfulness guard:** if the model claims a refund that no tool call made, the claim is sent back to
  the model to correct before the user sees it.

## Shadow traffic

A shadow test replays a sample of real requests against a candidate model without users ever seeing its
answers. Sampling happens after the response is sent; the redacted request goes onto a Redis stream, and
the worker calls the candidate directly (no routing, budgets or cache). Each pair is compared on embedding
similarity, latency, cost, tool-call agreement, JSON validity and, for a sample, a pairwise LLM judge that
sees the answers in random order. Chaos, eval runs, cache hits and requests the candidate already served
are never shadowed; a daily cap bounds the cost.

## Data stores

| Store | Holds | Why there |
|---|---|---|
| Postgres (Neon) + pgvector | Teams, keys, budgets and usage ledger, routes, traces, semantic cache vectors, prompts, eval datasets and results, agent data, shadow results | Durable, relational, queryable; pgvector avoids a separate vector database |
| Redis (Render Key Value) | Rate-limit windows, budget reservations, breaker state, latency stats, exact cache, trace and shadow queues | Shared fast state for every instance; atomic Lua scripts |

Budget counters in Redis can be rebuilt from the trace ledger in Postgres, so losing Redis loses no money
accounting. Schema changes are numbered SQL migrations (`migrations/`, applied by `scripts/migrate.py`).

## Deployment

- **Render** free web service (Singapore) runs `tomato.combined` with background jobs on, plus a free
  Key Value instance. **Neon** free Postgres in the same region. Pushing to `main` deploys;
  `/healthz` reports the live commit.
- **Staying inside free tiers:** the process pings its own public URL every 10 minutes so the instance
  never sleeps, and idle jobs check Redis before touching Postgres (with one safety check per hour), so
  the database can scale to zero between real requests.
- A GitHub Actions cron calls the same worker endpoints as a backup.

## Testing

- **pytest (hermetic):** about 250 tests against real Postgres and Redis with mock providers, covering
  every milestone; no API keys needed. `RUN_LIVE=1` adds tests against the real providers.
- **Smoke test** (`scripts/smoke_test.py`): 17 end-to-end checks against a deployed URL.
- **Load test** (`scripts/load_test.py`): 50 concurrent streams against a mock provider, measuring
  gateway overhead (results in the README).

## Trade-offs and what's next

- **Postgres for traces** instead of a column store: one fewer service; fine at this volume, would move to
  ClickHouse or similar at high traffic.
- **Single small instance:** p95 overhead is 3–12 ms locally but CPU-bound on Render's free fraction of a
  CPU at 50 streams; horizontal scaling works because all shared state is in Redis and Postgres.
- **At 10× traffic** the first limits are provider quotas (fallback can amplify into a retry storm, held
  back by the breaker), then embedding calls on the cache path, then hot Redis keys, then drain lag.
- **Next:** an MCP server exposing the gateway's tools, A/B routing by percentage, wider Hindi and Indian
  PII coverage, per-team cost alerts.
