"""Provider registry: which providers are enabled in this deployment."""

from dataclasses import replace
from functools import lru_cache

from tomato.catalog import REAL_MODELS, ModelSpec
from tomato.config import get_settings
from tomato.providers.base import Provider, ProviderError
from tomato.providers.mock import MockProvider
from tomato.providers.openai_compat import OpenAICompatProvider, Quirks

__all__ = ["Provider", "ProviderError", "registry", "available_models", "provider_names"]

# name -> (base_url, settings attribute holding the key, quirks)
REAL_PROVIDERS: dict[str, tuple[str, str, Quirks]] = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key", Quirks()),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter_api_key", Quirks()),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini_api_key",
        # Rejected live with 400 "Unknown name ..." / "Penalty is not enabled" (2026-12-21).
        Quirks(
            gemini_signatures=True,
            drop_params=frozenset(
                {"seed", "presence_penalty", "frequency_penalty", "logprobs", "top_logprobs"}
            ),
        ),
    ),
}


@lru_cache
def registry() -> dict[str, Provider]:
    s = get_settings()
    providers: dict[str, Provider] = {}
    for name, (base_url, key_attr, quirks) in REAL_PROVIDERS.items():
        key = getattr(s, key_attr)
        if name == "openrouter" and s.openrouter_ignore_hosts:
            quirks = replace(
                quirks, extra_body={"provider": {"ignore": list(s.openrouter_ignore_hosts)}}
            )
        if key:
            models = tuple(m for m in REAL_MODELS if m.provider == name)
            providers[name] = OpenAICompatProvider(name, base_url, key, models, quirks)
    for name in s.mock_providers:
        providers[name] = MockProvider(name)
    return providers


def _hidden(provider: str) -> bool:
    s = get_settings()
    return s.mock_pinned_only and provider in s.mock_providers


def provider_names() -> list[str]:
    """Names accepted by the X-Tomato-Chaos header (pinned-only mocks excluded)."""
    return [n for n in registry() if not _hidden(n)]


def available_models(pinned: str | None = None) -> list[ModelSpec]:
    """Models routing may use. A pinned-only mock is included only when the request named
    that exact model id."""
    return [
        m for p in registry().values() for m in p.models if not _hidden(p.name) or m.id == pinned
    ]
