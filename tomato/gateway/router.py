"""Build the ordered fallback chain for a request.

- A known model id ("groq/llama-3.3-70b-versatile") or a unique upstream name
  ("gemini-2.5-flash") goes first; the team's policy fills the rest of the chain.
- Any unknown name (e.g. "auto") routes purely by policy.
- The chain holds at most one model per provider, so a provider outage (or chaos
  header) costs one hop, not several.
"""

from tomato.catalog import ModelSpec

# Static prior for "fastest" until live TTFT stats replace it (M2).
_SPEED_PRIOR = {"groq": 0, "gemini": 1, "openrouter": 2}


def _policy_key(policy: str):
    if policy == "quality":
        return lambda m: (-m.quality, m.blended_usd_per_m)
    if policy == "fastest":
        return lambda m: (_SPEED_PRIOR.get(m.provider, 5), m.blended_usd_per_m)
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
) -> list[ModelSpec]:
    pool = [m for m in models if m.supports_tools or not needs_tools]
    pinned = find_model(requested, pool)
    ordered = sorted(pool, key=_policy_key(policy))
    chain: list[ModelSpec] = [pinned] if pinned else []
    seen = {pinned.provider} if pinned else set()
    for m in ordered:
        if m.provider not in seen:
            chain.append(m)
            seen.add(m.provider)
    return chain
