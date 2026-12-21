"""Build the ordered fallback chain for a request.

Policies
  cheapest  blended $/token (3:1 input:output), cheapest first
  fastest   live EWMA of time-to-first-byte per model (from the breaker's success
            records); models with no data yet use a per-provider prior
  quality   static quality rank
  ordered   (routes only) the route's model list, exactly in that order

Chain shape: a pinned model (if the request named a known model) goes first, then the
policy order. Policy-ordered chains hold at most one model per provider, so a provider
outage (or chaos header, or open breaker) costs one hop, not several.
"""

from collections.abc import Callable

from tomato.catalog import ModelSpec

# First-byte latency guess (ms) for models with no live data yet.
_SPEED_PRIOR_MS = {"groq": 400.0, "gemini": 900.0, "openrouter": 1500.0}
_DEFAULT_PRIOR_MS = 1000.0

LatencyFn = Callable[[str], float | None]


def _no_latency(_: str) -> float | None:
    return None


def _policy_key(policy: str, latency: LatencyFn):
    if policy == "quality":
        return lambda m: (-m.quality, m.blended_usd_per_m)
    if policy == "fastest":

        def fastest(m: ModelSpec):
            live = latency(m.id)
            guess = _SPEED_PRIOR_MS.get(m.provider, _DEFAULT_PRIOR_MS)
            return (live if live is not None else guess, m.blended_usd_per_m)

        return fastest
    return lambda m: (m.blended_usd_per_m, -m.quality)  # cheapest (default)


def find_model(requested: str, models: list[ModelSpec]) -> ModelSpec | None:
    for m in models:
        if m.id == requested:
            return m
    matches = [m for m in models if m.upstream == requested]
    return matches[0] if len(matches) == 1 else None


def build_chain(
    requested: str,
    policy: str,
    models: list[ModelSpec],
    *,
    needs_tools: bool = False,
    allow: tuple[str, ...] = (),
    latency: LatencyFn = _no_latency,
) -> list[ModelSpec]:
    pool = [m for m in models if m.supports_tools or not needs_tools]
    if allow:
        by_id = {m.id: m for m in pool}
        pool = [by_id[i] for i in allow if i in by_id]
        if policy == "ordered":
            return pool
    pinned = find_model(requested, pool)
    ordered = sorted(pool, key=_policy_key(policy, latency))
    chain: list[ModelSpec] = [pinned] if pinned else []
    seen = {pinned.provider} if pinned else set()
    for m in ordered:
        if m.provider not in seen:
            chain.append(m)
            seen.add(m.provider)
    return chain
