"""Cheap token estimates, used only when a provider does not report usage
(and later for budget reservations before a call). Real accounting uses provider usage."""

import json
from typing import Any


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def estimate_prompt_tokens(body: dict[str, Any]) -> int:
    total = 0
    for m in body.get("messages") or []:
        total += estimate_tokens(text_of(m.get("content"))) + 4
        for tc in m.get("tool_calls") or []:
            total += estimate_tokens(json.dumps(tc.get("function") or {}))
    if body.get("tools"):
        total += estimate_tokens(json.dumps(body["tools"]))
    return total
