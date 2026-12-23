import os
from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    # TOMATO_ENV_FILE lets scripts target another environment (e.g. .env.production.local).
    # Real environment variables always win over the file (that's how Vercel configures it).
    model_config = SettingsConfigDict(
        env_file=os.environ.get("TOMATO_ENV_FILE", ".env"), extra="ignore"
    )

    # Infrastructure
    database_url: str = "postgresql://tomato@localhost:5433/tomato"
    redis_url: str = "redis://localhost:6379/1"
    # Below the Redis host's connection cap (Render free Key Value: 50); a burst waits
    # briefly for a free connection instead of failing.
    redis_max_connections: int = 40

    # Providers: a provider is enabled when its key is set.
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None
    gemini_api_key: str | None = None

    # OpenRouter upstream hosts to exclude. CoreWeave (checked live 2026-12-21) returns tool
    # calls for llama-3.3-70b as plain text in `content` instead of `tool_calls`.
    openrouter_ignore_hosts: Annotated[list[str], NoDecode] = ["CoreWeave"]

    # Mock providers (names). Empty in production so routing never lands on a mock.
    mock_providers: Annotated[list[str], NoDecode] = []
    mock_latency_ms: int = 50
    mock_token_delay_ms: int = 5
    # Production load tests: mocks answer only requests that name them explicitly; they stay
    # out of "auto" routing, /api/eval/providers (chaos tests) and /v1/models.
    mock_pinned_only: bool = False

    # Grader test hooks
    enable_eval_hooks: bool = False

    # Secrets
    admin_token: str = "change-me"
    worker_secret: str = "change-me"

    # Money and limits
    usd_inr: float = 88.0
    default_rpm: int = 600

    # Auth cache
    auth_cache_ttl_s: int = 30

    # Traces: gateway -> Redis Stream -> drain -> Postgres
    trace_stream: str = "tomato:traces"
    trace_stream_maxlen: int = 200_000  # backlog cap if the drain stops running
    trace_emit_timeout_ms: int = 200  # never hold a request longer than this for tracing

    # Resilience: retries, backoff, timeouts
    retry_attempts_per_provider: int = 2  # 1 retry on 5xx/timeout/connection; 429 moves on
    retry_backoff_base_ms: int = 150
    retry_backoff_max_ms: int = 1500
    attempt_timeout_s: float = 45.0  # non-streaming call, whole response
    first_token_timeout_s: float = 20.0  # streaming: until the first chunk
    stream_idle_timeout_s: float = 30.0  # streaming: max gap between chunks
    request_deadline_s: float = 90.0  # no new attempt starts after this

    # Circuit breaker (per provider, shared via Redis)
    cb_bucket_s: int = 10
    cb_window_buckets: int = 3  # rolling window = 30 s
    cb_min_requests: int = 10
    cb_failure_rate: float = 0.5
    cb_consecutive_failures: int = 5
    cb_cooldown_s: float = 30.0  # first open period; doubles on each failed probe
    cb_max_cooldown_s: float = 300.0
    cb_half_open_probes: int = 3  # concurrent trial requests while half-open
    cb_probes_to_close: int = 2  # successful probes needed to close
    cb_probe_lease_s: float = 30.0  # a probe that never reports frees its slot after this
    cb_state_cache_s: float = 2.0  # how stale an instance's view of breaker state may be
    cb_redis_timeout_ms: int = 150  # breaker never holds a request longer than this
    chaos_feeds_breaker: bool = True  # chaos failures count like real ones

    # Live latency stats for the "fastest" policy
    latency_ewma_alpha: float = 0.2

    # Rate limits and budgets
    rate_limit_window_s: float = 60.0  # sliding window for per-key RPM
    budget_timezone: str = "Asia/Kolkata"  # day/month budget periods reset at IST midnight
    budget_completion_reserve_tokens: int = 512  # reserved when the request sets no max_tokens
    budget_reservation_ttl_s: float = 600.0  # an unsettled reservation stops counting after this
    limits_redis_timeout_ms: int = 150  # limits fail open if Redis is slower than this

    # Guardrails
    pii_redaction_enabled: bool = True
    pii_restore_responses: bool = True  # put original values back in what the client receives
    # Classifier for blocked topics the keyword pass misses (first available model wins).
    guardrail_classifier_models: Annotated[list[str], NoDecode] = [
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
    ]
    guardrail_classifier_timeout_s: float = 2.5
    json_repair_enabled: bool = True

    # Semantic cache
    cache_enabled: bool = True  # global switch; teams also have cache_enabled
    cache_embedding_provider: str = "gemini"  # "gemini" | "local" (offline hashing, dev/tests)
    cache_embedding_model: str = "gemini-embedding-001"
    cache_embedding_dim: int = 768  # must match migrations/004 vector(768)
    cache_embedding_timeout_s: float = 1.5  # slower than this -> treated as a miss
    cache_max_temperature: float = 0.5  # requests sampling hotter than this aren't cached
    cache_candidates: int = 5  # nearest entries checked against the entity guard
    cache_max_prompt_chars: int = 8000
    # Teams are charged this fraction of the original answer's cost for a cache hit (1.0 =
    # budgets behave the same with or without the cache; the provider saving is reported
    # separately as "saved by cache"). 0 makes hits free for teams.
    cache_hit_charge_fraction: float = 1.0

    # Evals: the runner calls the gateway over HTTP like any client
    gateway_url: str = "http://localhost:8000"
    eval_concurrency: int = 4
    eval_max_results_per_run: int = 2000
    eval_request_timeout_s: float = 120.0

    # Reference refund agent (a client of the gateway, like any team's app)
    agent_api_key: str | None = None  # the "support" team's key (scripts/setup_agent.py)
    agent_gateway_url: str | None = None  # default: GATEWAY_URL + "/v1"
    agent_model: str = "auto"  # "auto" -> the prompt version's model / team policy
    agent_prompt: str = "refund-agent"  # system prompt comes from the prompt registry
    agent_max_steps: int = 8

    # Long-running hosts (Render): run the background work in-process instead of relying
    # only on the cron. Serverless hosts (Vercel) leave this off and use the cron.
    background_jobs: bool = False
    # Uvicorn's per-request access log duplicates the traces; off by default in the
    # combined server (it costs real CPU on small instances).
    access_log: bool = False
    bg_trace_drain_every_s: float = 5.0
    bg_eval_tick_every_s: float = 10.0
    # Neon's free plan has 100 CU-hours a month and a compute sleeps after 5 idle minutes.
    # Idle background jobs therefore check Redis first and touch Postgres only when there is
    # work, plus one safety check per hour (an eval run whose flag was lost still finishes).
    bg_eval_idle_check_s: float = 3600.0
    bg_cache_sweep_every_s: float = 21600.0  # expired rows are already ignored by lookups
    bg_shadow_every_s: float = 10.0
    # Free Render instances sleep after 15 idle minutes (a ~30 s cold start). The process
    # pings its own public URL so the live link answers at once. Empty: use Render's
    # RENDER_EXTERNAL_URL when present; "off" disables it.
    keepalive_url: str = ""
    keepalive_every_s: float = 600.0

    # Shadow traffic (G3): sampled requests replayed against a candidate model
    shadow_stream: str = "tomato:shadow"
    shadow_stream_maxlen: int = 1000
    shadow_default_judge: str = "groq/openai/gpt-oss-120b"
    shadow_candidate_timeout_s: float = 60.0

    @field_validator(
        "mock_providers", "openrouter_ignore_hosts", "guardrail_classifier_models", mode="before"
    )
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @field_validator("*", mode="before")
    @classmethod
    def _trim(cls, v: object) -> object:
        """Values pasted into a host's dashboard often carry a trailing newline, a space or
        surrounding quotes. In an API key that makes the Authorization header illegal (seen
        in production: every provider call failed before it was sent). Trim them all."""
        if isinstance(v, str):
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1].strip()
        return v

    @field_validator("groq_api_key", "openrouter_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
