from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Infrastructure
    database_url: str = "postgresql://tomato@localhost:5433/tomato"
    redis_url: str = "redis://localhost:6379/1"

    # Providers: a provider is enabled when its key is set.
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None
    gemini_api_key: str | None = None

    # Mock providers (names). Empty in production so routing never lands on a mock.
    mock_providers: Annotated[list[str], NoDecode] = []
    mock_latency_ms: int = 50
    mock_token_delay_ms: int = 5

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

    @field_validator("mock_providers", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @field_validator("groq_api_key", "openrouter_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
