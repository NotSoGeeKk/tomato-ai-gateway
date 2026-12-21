"""Provider interface. Every adapter speaks OpenAI chat-completions shapes in and out.

- complete(): returns a full `chat.completion` dict including `usage`.
- stream():   yields `chat.completion.chunk` dicts; the LAST chunk carries `usage`
              (choices == []), regardless of what the client asked for. The gateway
              decides whether to forward it.
Failures raise ProviderError so the router can decide whether to fall back.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from tomato.catalog import ModelSpec

RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class ProviderError(Exception):
    """A provider call failed.

    kind: rate_limited | server_error | timeout | connection | provider_config | bad_request
    retryable: safe to retry the SAME provider (429, 5xx, timeouts, connection errors).
    Falling back to ANOTHER provider is always allowed: a 401/404 means our key or model
    config is broken there, and a 400 may be a provider-specific parameter quirk. Only if
    every provider rejects the request as bad does the client get a 400.
    """

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        kind: str,
        status: int | None = None,
        retryable: bool | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message
        self.kind = kind
        self.status = status
        self.retry_after = retry_after  # seconds, from a 429/503 Retry-After header
        self.retryable = (
            retryable
            if retryable is not None
            else kind in {"rate_limited", "server_error", "timeout", "connection", "chaos"}
        )

    @property
    def counts_against_provider(self) -> bool:
        """Does this failure say something about the provider's health (circuit breaker)?
        A 400 is about the client's request, so it doesn't."""
        return self.kind != "bad_request"

    @classmethod
    def from_status(
        cls, provider: str, status: int, message: str, retry_after: float | None = None
    ) -> "ProviderError":
        if status == 429:
            kind = "rate_limited"
        elif status >= 500:
            kind = "server_error"
        elif status == 408:
            kind = "timeout"
        elif status in (401, 403, 404):
            kind = "provider_config"
        else:
            kind = "bad_request"
        return cls(
            provider,
            message,
            kind=kind,
            status=status,
            retryable=status in RETRYABLE_STATUSES,
            retry_after=retry_after,
        )


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After in seconds (the HTTP-date form is rare from LLM APIs; ignored)."""
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None


class Provider(ABC):
    name: str
    models: tuple[ModelSpec, ...]

    @abstractmethod
    async def complete(self, body: dict[str, Any], model: ModelSpec) -> dict[str, Any]: ...

    @abstractmethod
    def stream(self, body: dict[str, Any], model: ModelSpec) -> AsyncIterator[dict[str, Any]]: ...
