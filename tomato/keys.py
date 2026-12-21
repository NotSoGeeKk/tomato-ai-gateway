"""API keys: high-entropy random tokens, stored only as sha256 hashes.

sha256 (not bcrypt) is fine here because keys are 256-bit random, so brute force is
infeasible, and a fast hash keeps auth off the latency budget.
"""

import hashlib
import secrets

KEY_PREFIX = "tmt_"


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def display_prefix(key: str) -> str:
    return key[:12]
