"""Structured-output enforcement for response_format json_object / json_schema.

1. The schema itself is checked before any provider call (bad schema -> 400).
2. The model's reply is parsed (markdown fences and surrounding prose are stripped) and
   validated with JSON Schema (draft 2020-12 unless the schema says otherwise).
3. If it doesn't parse or validate, the gateway makes ONE repair call to the same model:
   the original conversation + the bad reply + the exact validation errors.
4. If the repaired reply is still invalid, the client gets a 502 with the errors rather
   than JSON that breaks its parser.
Replies that are tool calls are not validated (the model chose a tool, not an answer).
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import exceptions as js_exceptions
from jsonschema import validators

from tomato.errors import invalid_request

_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


@dataclass(frozen=True)
class SchemaRequest:
    kind: str  # "json_object" | "json_schema"
    schema: dict[str, Any] | None
    name: str | None


def requested(body: dict[str, Any]) -> SchemaRequest | None:
    rf = body.get("response_format")
    if not isinstance(rf, dict):
        return None
    kind = rf.get("type")
    if kind == "json_object":
        return SchemaRequest("json_object", None, None)
    if kind != "json_schema":
        return None
    spec = rf.get("json_schema")
    if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
        raise invalid_request(
            "response_format.json_schema.schema must be a JSON Schema object.",
            "response_format",
        )
    schema = spec["schema"]
    cls = validators.validator_for(schema, default=validators.Draft202012Validator)
    try:
        cls.check_schema(schema)
    except js_exceptions.SchemaError as e:
        raise invalid_request(
            f"Invalid JSON Schema in response_format: {e.message}", "response_format"
        ) from None
    return SchemaRequest("json_schema", schema, spec.get("name"))


def extract_json(text: str | None) -> tuple[Any, str | None, str | None]:
    """(parsed value, clean JSON text, error). Accepts fenced or prose-wrapped JSON."""
    if text is None:
        return None, None, "the reply was empty"
    candidates = [text.strip()]
    m = _FENCE_RE.match(text)
    if m:
        candidates.insert(0, m.group(1).strip())
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    first, last = text.find("["), text.rfind("]")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    error = "the reply is not valid JSON"
    for c in candidates:
        try:
            value = json.loads(c)
        except json.JSONDecodeError as e:
            error = f"the reply is not valid JSON ({e.msg} at line {e.lineno} column {e.colno})"
            continue
        return value, c, None
    return None, None, error


def validate(value: Any, req: SchemaRequest) -> list[str]:
    """Human-readable validation errors (at most 8); empty list means valid."""
    if req.kind == "json_object":
        return [] if isinstance(value, dict) else ["the reply must be a JSON object"]
    cls = validators.validator_for(req.schema, default=validators.Draft202012Validator)
    errors = sorted(cls(req.schema).iter_errors(value), key=lambda e: list(e.absolute_path))
    out = []
    for e in errors[:8]:
        path = "/".join(str(p) for p in e.absolute_path) or "(root)"
        out.append(f"at {path}: {e.message}")
    return out


def check_reply(content: str | None, req: SchemaRequest) -> tuple[str | None, list[str]]:
    """(clean JSON text if valid, errors)."""
    value, clean, err = extract_json(content)
    if err:
        return None, [err]
    errors = validate(value, req)
    return (clean if not errors else None), errors


def repair_body(
    body: dict[str, Any], bad_reply: str | None, errors: list[str], req: SchemaRequest
) -> dict[str, Any]:
    target = (
        f"this JSON Schema:\n{json.dumps(req.schema, indent=2)}"
        if req.schema is not None
        else "a single JSON object"
    )
    fix = (
        "Your previous reply did not match the required output format.\n"
        "Problems:\n" + "\n".join(f"- {e}" for e in errors) + "\n\n"
        f"Reply again with ONLY JSON that satisfies {target}\n"
        "No markdown fences, no explanation."
    )
    messages = list(body["messages"]) + [
        {"role": "assistant", "content": bad_reply or ""},
        {"role": "user", "content": fix},
    ]
    repaired = {**body, "messages": messages, "stream": False}
    repaired.pop("stream_options", None)
    repaired.pop("tools", None)  # the repair turn must answer, not call tools
    repaired.pop("tool_choice", None)
    return repaired
