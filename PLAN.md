# Tomato AI Platform: build plan

## Decisions
- **Python 3.12 + FastAPI**, one repo, separate services as separate Vercel functions.
- **Deploy: Vercel Hobby (free)** + **Neon** Postgres (pgvector) + **Upstash** Redis, all in one region (us-east).
- **Providers:** Groq, OpenRouter, Gemini (all via OpenAI-compatible endpoints) + `mock-*` for load/chaos tests.
- **No always-on workers on Hobby:** background work is HTTP endpoints under `/internal/*` (secret-protected),
  triggered by GitHub Actions cron (free for public repos), by the dashboard before it reads traces,
  and by self-chaining for long eval runs.
- Circuit breaker + latency stats live in **Redis** (serverless instances share no memory).
- Traces stored in **Postgres** (no ClickHouse; one fewer service).
- Upstash free tier has a monthly command quota: keep Redis to ~1-2 round trips per request (single Lua script).

## Services (one URL, routed by vercel.json)
| Path | Service | Function |
|---|---|---|
| `/v1/*`, `/api/eval/*` | Gateway (data plane) | `api/gateway.py` |
| `/api/control/*`, `/admin/*` | Control plane + admin UI | `api/control.py` |
| `/internal/*` | Worker (trace drain, eval jobs, shadow) | `api/worker.py` |
| `/agent/*` | Refund agent (M8) | `api/agent.py` |

## Milestones
- [x] **0. Scaffold:** repo, config, migrations, mock providers, eval hooks, chat endpoint, chain routing, chaos, tests
- [x] **M1** real providers: one OpenAI-compatible adapter + per-provider quirks (Groq, OpenRouter, Gemini);
  stream/tool/usage normalization; fallback on any provider error (400 only if all reject); live suite green
  - Live models (checked 2026-12-21): groq gpt-oss-120b / qwen3.8-27b / gpt-oss-20b; openrouter llama-3.3-70b;
    gemini 3.5-flash-lite / 2.5-flash. Groq + gemini-2.5-flash prices unverified (see catalog.py).
- [x] **M7** traces: one per request (route, model, tokens, ₹, latency/TTFT/provider/overhead, fallbacks,
  chaos, session); XADD after the last byte (200 ms cap, drop+count on failure) -> consumer-group drain
  (idempotent, reclaims crashed drains) -> Postgres; dashboard at `/admin` (p50/p95, error rate, spend by
  team, provider health incl. hidden fallback failures, trace explorer); GitHub Actions cron + drain-on-read
- [ ] **M2** retries + backoff + deadline, Redis circuit breaker, live "fastest" stats
- [ ] **M3** RPM limits + token/₹ budgets (reserve -> settle), clear 429s
- [ ] **M5** PII redaction (phone/email/Aadhaar+Verhoeff/PAN), blocked topics, JSON-schema repair
- [ ] **M4** semantic cache (pgvector, Gemini embeddings, entity guard, per-team threshold/TTL)
- [ ] **M6** prompt registry (versions + labels, promote = move label), eval datasets + runner
- [ ] **M8** refund agent on mock orders DB through the gateway
- [ ] **G1** admin UI (Jinja + HTMX), **G2** load test (50 streams vs mock), deploy, README
- [ ] **Bonus** MCP server, Hindi PII, A/B routing, shadow traffic (G3)

## Walkthrough answers (keep updated)
- **Hot path ends** when `[DONE]` is flushed; usage settle + trace XADD are fire-and-forget after.
- **Breaker:** per provider in Redis; opens at >=50% errors over 30s with >=10 calls (or 5 consecutive),
  half-open after 30s with up to 3 probes; chaos-injected failures don't feed it by default.
- **Cache safety:** partitioned by team+model+prompt version+system/tools hash; prior turns must match
  exactly; entity guard (IDs, numbers, dates must match); high threshold; no caching tool calls.
- **10x traffic:** provider quotas first (fallback can amplify into a retry storm -> breaker + retry budget),
  then embedding calls on the cache path, then hot Redis keys, then trace drain lag.
