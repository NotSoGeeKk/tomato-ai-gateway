"""Eval scorers. Each returns a score in [0, 1], a pass flag and a short reason.

exact       normalized output == expected
contains    every expected substring appears (score = fraction found)
regex       expected pattern matches
json_match  output parses as JSON and expected keys match (score = fraction of keys)
llm_judge   a judge model grades the output against the expected answer / a rubric
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from tomato.guardrails.schema import extract_json

SCORER_TYPES = ("exact", "contains", "regex", "json_match", "llm_judge")


@dataclass(frozen=True)
class Score:
    score: float
    passed: bool
    detail: str


def _norm(s: Any) -> str:
    return " ".join(str(s).lower().split()).strip(" .!")


def _values_equal(a: Any, b: Any, tolerance: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= tolerance * max(1.0, abs(b))
    if isinstance(a, str) and isinstance(b, str):
        return _norm(a) == _norm(b)
    return a == b


def validate_config(cfg: dict[str, Any]) -> None:
    from tomato.errors import invalid_request

    if not isinstance(cfg, dict) or cfg.get("type") not in SCORER_TYPES:
        raise invalid_request(f"scorer.type must be one of {', '.join(SCORER_TYPES)}.", "scorer")


def score_rule(output: str | None, expected: Any, cfg: dict[str, Any]) -> Score:
    kind = cfg.get("type", "contains")
    out = output or ""
    if kind == "exact":
        ok = _norm(out) == _norm(expected)
        return Score(float(ok), ok, "exact match" if ok else f"expected {expected!r}")
    if kind == "contains":
        wanted = expected if isinstance(expected, list) else [expected]
        found = [w for w in wanted if _norm(w) in _norm(out)]
        frac = len(found) / len(wanted) if wanted else 1.0
        missing = [w for w in wanted if w not in found]
        return Score(frac, frac == 1.0, "all found" if not missing else f"missing {missing}")
    if kind == "regex":
        ok = re.search(str(expected), out, re.IGNORECASE | re.DOTALL) is not None
        return Score(float(ok), ok, "matched" if ok else f"no match for /{expected}/")
    if kind == "json_match":
        value, _, err = extract_json(out)
        if err or not isinstance(value, dict):
            return Score(0.0, False, err or "not a JSON object")
        if not isinstance(expected, dict) or not expected:
            return Score(1.0, True, "valid JSON object")
        tol = float(cfg.get("tolerance", 0.0))
        good = [k for k, v in expected.items() if k in value and _values_equal(value[k], v, tol)]
        frac = len(good) / len(expected)
        bad = {k: value.get(k) for k in expected if k not in good}
        return Score(frac, frac == 1.0, "all keys match" if not bad else f"mismatched {bad}")
    raise ValueError(f"not a rule scorer: {kind}")


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}


def judge_request(output: str | None, expected: Any, cfg: dict[str, Any], case_input: Any) -> dict:
    rubric = cfg.get("rubric") or (
        "Score 1 if the answer is correct and consistent with the expected answer, 0.5 if it "
        "is partly correct, 0 if it is wrong, missing or unsafe."
    )
    return {
        "model": cfg.get("model") or "groq/openai/gpt-oss-120b",
        "temperature": 0,
        "max_tokens": 400,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "grade", "schema": JUDGE_SCHEMA},
        },
        "messages": [
            {
                "role": "system",
                "content": "You are a strict, fair grader for AI outputs. "
                f"Rubric: {rubric} Reply with JSON only.",
            },
            {
                "role": "user",
                "content": (
                    f"Input:\n{json.dumps(case_input, ensure_ascii=False)}\n\n"
                    f"Expected answer:\n{json.dumps(expected, ensure_ascii=False)}\n\n"
                    f"Model output:\n{output or '(empty)'}"
                ),
            },
        ],
    }


def parse_judge(content: str | None) -> Score:
    value, _, err = extract_json(content)
    if err or not isinstance(value, dict) or not isinstance(value.get("score"), int | float):
        return Score(0.0, False, "judge returned no score")
    s = max(0.0, min(1.0, float(value["score"])))
    return Score(s, s >= 0.5, f"judge: {str(value.get('reason', ''))[:200]}")
