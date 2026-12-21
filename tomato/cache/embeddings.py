"""Text embeddings for the semantic cache.

- "gemini": gemini-embedding-001 through Google's OpenAI-compatible endpoint, reduced to
  768 dims (Matryoshka). Verified live 2026-12-21: dimensions=768 honored, ~400 ms per
  call, vectors not unit-length (we normalize).
- "local": deterministic feature-hashing embedder (content words, crude stemming). No
  network; used for tests and offline dev. Its vectors live in a different space, so the
  embedder id is part of every cache scope and the two never get compared.
"""

import hashlib
import math
import re

import httpx

from tomato.config import get_settings
from tomato.resources import http_client

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"

_STOP = frozenset(
    "a an the i me my we our you your he she it its they them is are was were be been am do "
    "does did to of in on at for with by from and or but if so as that this these those can "
    "could would should will shall may might please hi hello hey there what how".split()
)


class EmbeddingError(Exception):
    pass


def embedder_id() -> str:
    s = get_settings()
    if s.cache_embedding_provider == "gemini":
        return f"gemini:{s.cache_embedding_model}:{s.cache_embedding_dim}"
    return f"local:hash:{s.cache_embedding_dim}"


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def local_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    words = [_stem(w) for w in re.findall(r"[a-z0-9\[\]_]+", text.lower()) if w not in _STOP]
    feats = words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]
    for f in feats:
        h = hashlib.blake2b(f.encode(), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "big") % dim
        sign = 1.0 if h[4] & 1 else -1.0
        vec[idx] += sign * (1.0 if " " not in f else 0.5)
    if not any(vec):
        vec[0] = 1.0
    return _normalize(vec)


async def embed(text: str) -> list[float]:
    s = get_settings()
    if s.cache_embedding_provider != "gemini":
        return local_embed(text, s.cache_embedding_dim)
    if not s.gemini_api_key:
        raise EmbeddingError("GEMINI_API_KEY not set")
    client = await http_client.get()
    try:
        r = await client.post(
            GEMINI_URL,
            headers={"Authorization": f"Bearer {s.gemini_api_key}"},
            json={
                "model": s.cache_embedding_model,
                "input": text,
                "dimensions": s.cache_embedding_dim,
            },
        )
    except httpx.HTTPError as e:
        raise EmbeddingError(type(e).__name__) from None
    if r.status_code != 200:
        raise EmbeddingError(f"HTTP {r.status_code}")
    vec = r.json()["data"][0]["embedding"]
    if len(vec) != s.cache_embedding_dim:
        raise EmbeddingError(f"expected {s.cache_embedding_dim} dims, got {len(vec)}")
    return _normalize(vec)
