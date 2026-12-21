"""Vercel function entrypoint for the reference refund agent (see vercel.json rewrites)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomato.agent.app import app  # noqa: E402

__all__ = ["app"]
