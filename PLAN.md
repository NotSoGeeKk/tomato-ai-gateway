# Tomato AI Platform: build plan

## Decisions
- **Python 3.12 + FastAPI**, one repo, separate services as separate Vercel functions.
- **Deploy: Render** free web service + free Key Value (Vercel and Upstash asked for a card) + **Neon**
  Postgres (pgvector), all in Singapore. `vercel.json` still works for a serverless deploy.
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
| `/agent`, `/agent/*` | Reference refund agent (M8) | `api/agent.py` |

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
- [x] **M2** retries (5xx/timeout/connection: 1 retry, exp backoff + jitter, Retry-After), 429 -> next
  provider, TTFT/idle/attempt timeouts + request deadline; Redis circuit breaker shared by all instances
  (cached state, fails open, last-resort bypass); policies cheapest/fastest (live EWMA)/quality + named
  routes (incl. `ordered`) via `model` or `X-Tomato-Route`; breaker column on dashboard
- [x] **M3** per-key RPM (exact sliding window, OpenAI-style 429 + x-ratelimit-* headers); per-team ₹ and
  token budgets per day/month/total in IST (integer micro-₹; reserve-then-settle so bursts can't overspend;
  counters rebuilt from the trace ledger; fail open); team/key/usage admin API; live check: budget tokens ==
  provider-reported tokens (432/432), spend == ledger. OpenRouter host CoreWeave excluded (tool calls as text)
- [x] **M5** PII (phone/email/Aadhaar [4-4-4, Verhoeff or keyword]/PAN, Devanagari digits + Hindi keywords)
  redacted before providers, classifier and traces; restored for the client incl. streamed + tool-call args;
  placeholder note so models use them (live: 4/4 models repeat + pass to tools). Blocked topics: stem keywords
  then gpt-oss-20b classifier (~450 ms, only for teams with topics; fails open). JSON schema: validate, strip
  fences, one repair with exact errors, 502 if still invalid; streamed schema requests validated first
- [x] **M4** semantic cache: exact layer (Redis, ~3 ms) + semantic layer (pgvector, gemini-embedding-001 @768,
  exact cosine within team+scope); scope = model/route + full history + tools + format + sampling; entity
  guard (numbers/ids/placeholders/names/negation); only clean text answers stored; per-team threshold (0.95)
  /TTL/enable; embed only when the scope has entries; hits charged through budgets (saved spend reported);
  redacted storage; skip/refresh header; purge + sweep. Live: paraphrases 0.994/0.970 hit, 'refund policy'
  0.916 / 'order 4522' 0.928 / negation 0.855 miss
- [x] **M6** prompt registry: immutable versions with {{variables}}, default params/model, labels, promote =
  move label (audited, live within 5 s, rollback = promote old), `prompt` field in chat requests (rendered
  before PII redaction). Evals: datasets + scorers (exact/contains/regex/json_match/llm_judge), runs = versions
  x models x cases through the gateway (pinned, fallback off, cache skipped, traced), SKIP LOCKED work queue,
  transient errors retried, summary accuracy/pass rate/p50/p95/cost + best; admin page /admin/prompts with
  one-click promote. Live: refund-decider v1 0.58 -> v2 1.00 on gpt-oss-20b and gemini-3.5-flash-lite;
  best = v2 on gpt-oss-20b (12x cheaper); promoted from the UI
- [x] **M8** refund agent: separate service (/agent, own `refund_agent` schema, fictional seed data), OpenAI
  SDK -> gateway with the support team's key; system prompt + model from the registry (refund-agent@production);
  tools lookup_customer / list_recent_orders / get_order / request_refund (policy-in-code, atomic) /
  escalate_to_human; identity-first + ownership checks; refund-claim guard; X-Tomato-Session per conversation,
  dashboard deep link. Live: 6 scenarios incl. Hindi + jailbreak all truthful; Groq 429s opened its breaker
  and the agent kept working on OpenRouter
- [x] **Deploy**: https://tomato-ai-gateway-onjx.onrender.com (Render free web service + free Key Value,
  Singapore; Neon `orange-feather-44429449` Singapore, pgvector 0.8.7). Smoke test 17/17 on production,
  gateway overhead 2-4 ms. GitHub Actions cron verified. Found in prod: pasted keys with trailing
  newlines (settings now trimmed), flaky cache check (truncated replies are never cached, by design)
- [x] **G2** load test: 50 concurrent streams. Local p95 overhead 3.3-11.5 ms (pass). Render free (fraction of 1 CPU):
  p95 9.6 ms @10, 22.6 ms @20, 77.5-98.8 ms @50 (CPU-bound). 2-5% connect failures at the host's edge (not the app).
  Numbers + method in README
- [x] **G1** admin UI: /admin/teams (team list with spend vs budget, create team + first key shown once, budgets /
  period / policy / blocked topics / cache settings, keys: create (shown once) / RPM / revoke, team + global routes,
  circuit breakers with reset); shared nav across /admin, /admin/teams, /admin/prompts
- [x] **G3** shadow traffic: per-team (or global) config with sample rate, judge rate, daily cap, pause.
  After the response is sent, the redacted request is queued (Redis stream, consumer group) and replayed
  against the candidate by the background worker; compared on cosine similarity, latency, cost, tool-call
  agreement, JSON validity and a pairwise LLM judge (random A/B order). Never shadowed: chaos, eval runs,
  cache hits, n>1, requests the candidate already served. Report at /admin/shadow. Live (local, gpt-oss-20b
  vs gemini-3.5-flash-lite, n=8): candidate 5.05x cost, p50 2.88 s vs 644 ms, similarity 0.88, judge 50/25/25
- [ ] **Bonus** MCP server, Hindi PII, A/B routing

## Walkthrough answers (keep updated)
- **Hot path ends** when `[DONE]` is flushed; usage settle + trace XADD are fire-and-forget after.
- **Breaker:** per provider, state in Redis so every serverless instance agrees; each instance caches it
  for 2 s (closed = zero Redis calls). Opens at >=50% failures over a 30 s window with >=10 calls, or 5
  failures in a row. Open = skipped without a call. After 30 s: half-open, up to 3 concurrent probes;
  2 successes close it, a failed probe reopens with the cooldown doubled (max 5 min). Counts 429/5xx/
  timeouts/connection/401/404 and chaos failures (chaos simulates a real outage; CHAOS_FEEDS_BREAKER=false
  to exclude); never 400s. Fails open if Redis is down; if every provider is open we still try them rather
  than 503 on breaker state alone.
- **Cache safety:** answers are reused only within one team and an identical context (model/route, every
  earlier message incl. tool results, tools, output format, sampling); only the last user message is compared
  by meaning, at >=0.95 cosine (live: paraphrase 0.97-0.99, different question 0.916); then numbers, ids,
  PII placeholders, names and negation must match exactly ("order 4521" vs "4522" = 0.928 similar). Never
  cached: tool calls, truncated/failed/schema-invalid replies, temperature > 0.5. Stored redacted, so an
  answer computed for [PHONE_1] is valid for any phone. Any cache error is a miss.
- **10x traffic:** provider quotas first (fallback can amplify into a retry storm -> breaker + retry budget),
  then embedding calls on the cache path (~450 ms each, only for scopes with entries; Gemini free-tier RPM), then hot Redis keys, then trace drain lag.
