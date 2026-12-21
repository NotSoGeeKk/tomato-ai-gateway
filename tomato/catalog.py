"""Model catalog: what each provider serves, its price and a quality rank.

Public model ids are "<provider>/<upstream model>", e.g. "groq/openai/gpt-oss-120b".
Any other model name (e.g. "auto") is routed by the team's policy.

Model lists were checked live against each provider's /models endpoint on 2026-12-21.
Prices are USD per 1M tokens. Sources (2026-12-21):
  - gemini-3.5-flash-lite: Google AI Studio pricing page (verified).
  - OpenRouter models: OpenRouter /models pricing (what we are actually billed).
  - Groq + gemini-2.5-flash: NOT published where we could read them; we use the same
    model's OpenRouter listing (or last known list price) as a reference. Unverified.
Where a provider reports the real cost per request (OpenRouter `usage.cost`), budgets
use that instead of this table.
"""

from dataclasses import dataclass, field

from tomato.config import get_settings


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    upstream: str  # model name the provider expects
    input_usd_per_m: float
    output_usd_per_m: float
    quality: int  # higher is better; used by the "quality" policy
    supports_tools: bool = True
    # Params sent unless the client sets them (e.g. keep reasoning models snappy).
    default_params: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def id(self) -> str:
        return f"{self.provider}/{self.upstream}"

    def cost_inr(self, prompt_tokens: int, completion_tokens: int) -> float:
        usd_micro = prompt_tokens * self.input_usd_per_m + completion_tokens * self.output_usd_per_m
        return usd_micro / 1e6 * get_settings().usd_inr

    @property
    def blended_usd_per_m(self) -> float:
        # Typical chat traffic is input-heavy; weight 3:1 for "cheapest" ordering.
        return (3 * self.input_usd_per_m + self.output_usd_per_m) / 4


_GROQ_GPT_OSS = {"reasoning_effort": "low", "include_reasoning": False}

REAL_MODELS: tuple[ModelSpec, ...] = (
    # Groq: very fast inference on open models. Prices: OpenRouter reference (unverified).
    ModelSpec("groq", "openai/gpt-oss-120b", 0.037, 0.17, quality=85, default_params=_GROQ_GPT_OSS),
    ModelSpec("groq", "qwen/qwen3.8-27b", 0.06, 1.96, quality=82),
    ModelSpec("groq", "openai/gpt-oss-20b", 0.017, 0.085, quality=70, default_params=_GROQ_GPT_OSS),
    # OpenRouter: aggregator. Non-reasoning models only (reasoning ones took ~10 s).
    ModelSpec("openrouter", "meta-llama/llama-3.3-70b-instruct", 0.59, 0.79, quality=78),
    # Google Gemini via its OpenAI-compatible endpoint.
    ModelSpec("gemini", "gemini-3.5-flash-lite", 0.30, 2.50, quality=84),
    ModelSpec("gemini", "gemini-2.5-flash", 0.30, 2.50, quality=83),
)


def mock_models(name: str) -> tuple[ModelSpec, ...]:
    # Priced so mocks sort predictably in policies during local dev and load tests.
    return (ModelSpec(name, "mock-1", 0.01, 0.02, quality=50),)
