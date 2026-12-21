"""M5: PII redaction/restoration, blocked topics, JSON-schema validation with repair."""

import json

import pytest

from tomato.config import get_settings
from tomato.errors import APIError
from tomato.guardrails import pii, schema, topics
from tomato.observability.drain import drain
from tomato.providers import registry
from tomato.resources import pg_pool

PHONE, EMAIL, AADHAAR, PAN = (
    "+91 98765 43210",
    "priya.sharma@gmail.com",
    "2345 6789 0123",
    "ABCDE1234F",
)
PII_MSG = (
    f"I'm Priya, phone {PHONE}, email {EMAIL}, aadhaar {AADHAAR}, PAN {PAN}. Refund order 4521."
)
RAW_VALUES = [PHONE, "9876543210", EMAIL, AADHAAR, "234567890123", PAN]


def chat_body(content=PII_MSG, model="mock-a/mock-1", **kw):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def capture(monkeypatch, name="mock-a", reply=None, replies=None):
    """Record every body provider `name` receives; optionally override its reply text."""
    p = registry()[name]
    seen: list[dict] = []
    original_complete, original_stream = p.complete, p.stream
    queue = list(replies or [])

    async def complete(body, model):
        seen.append(json.loads(json.dumps(body)))
        out = await original_complete(body, model)
        text = queue.pop(0) if queue else reply
        if text is not None:
            out["choices"][0]["message"]["content"] = text
        return out

    async def stream(body, model):
        seen.append(json.loads(json.dumps(body)))
        async for c in original_stream(body, model):
            yield c

    monkeypatch.setattr(p, "complete", complete)
    monkeypatch.setattr(p, "stream", stream)
    return seen


async def trace_for(r) -> dict:
    await drain(max_seconds=5)
    row = await (await pg_pool.get()).fetchrow(
        "select * from traces where request_id=$1", r.headers["x-request-id"]
    )
    out = dict(row)
    out["metadata"] = json.loads(out["metadata"])
    return out


# --- PII detection ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("+91 98765 43210", "PHONE"),
        ("9876543210", "PHONE"),
        ("098765-43210", "PHONE"),
        ("+91-9876543210", "PHONE"),
        ("919876543210", "PHONE"),
        ("a.b+tag@company.co.in", "EMAIL"),
        ("1234 5678 9012", "AADHAAR"),
        ("2345-6789-0123", "AADHAAR"),
        ("499118665246", "AADHAAR"),  # bare, but passes the Verhoeff checksum
        ("ABCDE1234F", "PAN"),
        ("abcde1234f", "PAN"),
        ("९८७६५४३२१०", "PHONE"),  # Devanagari digits
    ],
)
def test_detects(text, kind):
    spans = pii.find_pii(f"value: {text} end")
    assert [s[2] for s in spans] == [kind]


@pytest.mark.parametrize(
    "text",
    [
        "order 123456789012 shipped",  # bare 12 digits, bad checksum, no context
        "order #45121, 2 items at 14:30, total 1299",
        "call 12345",  # too short
        "ABCDE12345",  # not a PAN shape
        "AbCdE1234F",  # mixed case
        "5876543210",  # mobiles start 6-9
    ],
)
def test_ignores_non_pii(text):
    assert pii.find_pii(text) == []


def test_aadhaar_context_keyword_english_and_hindi():
    assert pii.find_pii("aadhar no 234567890123")[0][2] == "AADHAAR"
    assert pii.find_pii("मेरा आधार २३४५६७८९०१२३ है")[0][2] == "AADHAAR"


def test_same_value_same_placeholder_across_formats():
    r = pii.Redactor()
    out = r.redact("call +91 98765 43210 or 9876543210 or ९८७६५४३२१०")
    assert out == "call [PHONE_1] or [PHONE_1] or [PHONE_1]"
    assert r.restore(out).startswith("call +91 98765 43210")


def test_redact_body_covers_every_message_kind():
    r = pii.Redactor()
    body = {
        "messages": [
            {"role": "system", "content": f"Support for {EMAIL}"},
            {"role": "user", "content": [{"type": "text", "text": f"my phone {PHONE}"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"pan": PAN})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"aadhaar": AADHAAR})},
        ]
    }
    dumped = json.dumps(pii.redact_body(body, r))
    assert not any(v in dumped for v in [EMAIL, PHONE, PAN, AADHAAR])
    assert all(t in dumped for t in ["[EMAIL_1]", "[PHONE_1]", "[PAN_1]", "[AADHAAR_1]"])
    assert body["messages"][0]["content"].endswith(EMAIL)  # original untouched


def test_stream_restore_at_every_split_point():
    r = pii.Redactor()
    redacted = r.redact(f"Reach {PHONE} / {EMAIL}, ok? [not a token] [")
    original = r.restore(redacted)
    for cut1 in range(len(redacted)):
        for cut2 in (cut1 + 3, cut1 + 9):
            pieces = [redacted[:cut1], redacted[cut1:cut2], redacted[cut2:]]
            cr = pii.ChunkRestorer(r)
            out = ""
            for k, piece in enumerate(pieces):
                ch = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": "stop" if k == 2 else None,
                        }
                    ]
                }
                out += cr.process(ch)["choices"][0]["delta"].get("content") or ""
            assert out == original, (cut1, cut2)


# --- PII through the gateway -----------------------------------------------------------


async def test_provider_never_sees_pii_and_client_gets_it_back(gateway, auth, monkeypatch):
    seen = capture(monkeypatch)
    r = await gateway.post("/v1/chat/completions", headers=auth, json=chat_body())
    assert r.status_code == 200
    sent = json.dumps(seen[0])
    assert not any(v in sent for v in RAW_VALUES)
    assert "[PHONE_1]" in sent and "[AADHAAR_1]" in sent
    reply = r.json()["choices"][0]["message"]["content"]  # mock echoes the user text
    assert PHONE in reply and EMAIL in reply and "[PHONE_1]" not in reply


async def test_streaming_pii_restored_for_client(gateway, auth, monkeypatch):
    seen = capture(monkeypatch)
    r = await gateway.post("/v1/chat/completions", headers=auth, json=chat_body(stream=True))
    text = "".join(
        json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
        for line in r.text.splitlines()
        if line.startswith("data: {") and '"choices":[{' in line
    )
    assert PHONE in text and EMAIL in text
    assert not any(v in json.dumps(seen[0]) for v in RAW_VALUES)


async def test_tool_call_arguments_get_real_values(gateway, auth):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "find_customer",
                "parameters": {
                    "type": "object",
                    "properties": {"phone": {"type": "string"}},
                    "required": ["phone"],
                },
            },
        }
    ]
    r = await gateway.post(
        "/v1/chat/completions", headers=auth, json=chat_body(f"look up {PHONE}", tools=tools)
    )
    args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert PHONE in args["phone"]  # the tool gets the real number, the provider never did


async def test_traces_hold_only_redacted_text(gateway, auth):
    r = await gateway.post("/v1/chat/completions", headers=auth, json=chat_body())
    t = await trace_for(r)
    blob = json.dumps(t, default=str)
    assert not any(v in blob for v in RAW_VALUES)
    assert t["metadata"]["pii_redacted"] == {"phone": 1, "email": 1, "aadhaar": 1, "pan": 1}
    assert "[PHONE_1]" in t["metadata"]["request_preview"]
    assert "[PHONE_1]" in t["metadata"]["response_preview"]


def test_error_messages_are_redacted_in_traces():
    from tomato.observability.trace import TraceContext

    ctx = TraceContext(request_id="r", started=0.0, ts=0.0, endpoint="x")
    ctx.fail(APIError(400, f"bad input near '{PHONE}'", "invalid_request_error"))
    assert PHONE not in ctx.error_message and "[PHONE_1]" in ctx.error_message


async def test_restore_can_be_disabled(gateway, auth, monkeypatch):
    monkeypatch.setattr(get_settings(), "pii_restore_responses", False)
    r = await gateway.post("/v1/chat/completions", headers=auth, json=chat_body())
    reply = r.json()["choices"][0]["message"]["content"]
    assert "[PHONE_1]" in reply and PHONE not in reply


# --- blocked topics --------------------------------------------------------------------


async def blocked_team(gateway, topics_):
    key = (await gateway.post("/api/eval/team", json={"blocked_topics": topics_})).json()["api_key"]
    return {"Authorization": f"Bearer {key}"}


async def test_keyword_block_never_reaches_provider(gateway, monkeypatch):
    h = await blocked_team(gateway, ["politics", "crypto"])
    seen = capture(monkeypatch)
    r = await gateway.post(
        "/v1/chat/completions", headers=h, json=chat_body("Who wins the political debate tonight?")
    )
    assert r.status_code == 400
    e = r.json()["error"]
    assert e["code"] == "content_policy_violation" and "politics" in e["message"]
    assert seen == []
    t = await trace_for(r)
    assert t["metadata"]["blocked_topic"] == {"topic": "politics", "via": "keyword"}


async def test_allowed_message_passes(gateway, monkeypatch):
    h = await blocked_team(gateway, ["politics"])

    async def no(text, topics_):
        return None, {"model": "stub"}

    monkeypatch.setattr(topics, "_classify_llm", no)
    r = await gateway.post(
        "/v1/chat/completions", headers=h, json=chat_body("Where is order 4521?")
    )
    assert r.status_code == 200


async def test_classifier_catches_what_keywords_miss(gateway, monkeypatch):
    h = await blocked_team(gateway, ["crypto"])
    calls = []

    async def classify(text, topics_):
        calls.append(text)
        return ("crypto" if "bitcoin" in text else None), {"model": "stub"}

    monkeypatch.setattr(topics, "_classify_llm", classify)
    topics._cache.clear()
    body = chat_body(f"Should I put my savings into bitcoin? call {PHONE}")
    r = await gateway.post("/v1/chat/completions", headers=h, json=body)
    assert r.status_code == 400 and "crypto" in r.json()["error"]["message"]
    assert PHONE not in calls[0] and "[PHONE_1]" in calls[0]  # classifier sees redacted text
    await gateway.post("/v1/chat/completions", headers=h, json=body)
    assert len(calls) == 1  # verdict cached
    assert (await trace_for(r))["metadata"]["blocked_topic"]["via"] == "classifier"


async def test_classifier_outage_fails_open(gateway, monkeypatch):
    h = await blocked_team(gateway, ["crypto"])

    async def broken(text, topics_):
        raise TimeoutError

    monkeypatch.setattr(topics, "_classify_llm", broken)
    topics._cache.clear()
    r = await gateway.post("/v1/chat/completions", headers=h, json=chat_body("Is bitcoin up?"))
    assert r.status_code == 200
    assert (await trace_for(r))["metadata"]["topic_classifier"] == {"error": "TimeoutError"}
    r = await gateway.post("/v1/chat/completions", headers=h, json=chat_body("crypto tips?"))
    assert r.status_code == 400  # keyword policy still applies


# --- JSON schema ---------------------------------------------------------------------------

REFUND_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "deny", "escalate"]},
        "amount_inr": {"type": "number", "minimum": 0},
    },
    "required": ["decision", "amount_inr"],
    "additionalProperties": False,
}
RF = {"type": "json_schema", "json_schema": {"name": "refund", "schema": REFUND_SCHEMA}}


async def test_valid_reply_is_unwrapped_from_fences(gateway, auth, monkeypatch):
    capture(monkeypatch, reply='```json\n{"decision": "approve", "amount_inr": 249}\n```')
    r = await gateway.post(
        "/v1/chat/completions", headers=auth, json=chat_body("decide", response_format=RF)
    )
    assert r.status_code == 200
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == {
        "decision": "approve",
        "amount_inr": 249,
    }
    assert (await trace_for(r))["metadata"]["schema"] == {"valid": True, "repaired": False}


async def test_invalid_reply_is_repaired_once(gateway, auth, monkeypatch):
    seen = capture(
        monkeypatch,
        replies=[
            'Sure! {"decision": "maybe", "amount": "lots"}',
            '{"decision": "escalate", "amount_inr": 0}',
        ],
    )
    r = await gateway.post(
        "/v1/chat/completions", headers=auth, json=chat_body("decide", response_format=RF)
    )
    assert r.status_code == 200
    assert json.loads(r.json()["choices"][0]["message"]["content"])["decision"] == "escalate"
    assert len(seen) == 2
    repair_prompt = seen[1]["messages"][-1]["content"]
    assert "'maybe' is not one of" in repair_prompt and "amount_inr" in repair_prompt
    t = await trace_for(r)
    assert t["metadata"]["schema"]["repaired"] is True
    # usage returned to the client (and traced) covers both provider calls
    assert t["total_tokens"] == r.json()["usage"]["total_tokens"]
    assert r.json()["usage"]["prompt_tokens"] > 0


async def test_still_invalid_after_repair_is_502(gateway, auth, monkeypatch):
    seen = capture(monkeypatch, reply="not json at all")
    r = await gateway.post(
        "/v1/chat/completions", headers=auth, json=chat_body("decide", response_format=RF)
    )
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "json_schema_validation_failed"
    assert len(seen) == 2  # exactly one repair attempt


async def test_invalid_schema_is_400(gateway, auth, monkeypatch):
    seen = capture(monkeypatch)
    bad = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "banana"}}}
    r = await gateway.post(
        "/v1/chat/completions", headers=auth, json=chat_body("x", response_format=bad)
    )
    assert r.status_code == 400 and seen == []


async def test_json_object_mode_repairs_non_object(gateway, auth, monkeypatch):
    capture(monkeypatch, replies=["[1, 2, 3]", '{"ok": true}'])
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json=chat_body("x", response_format={"type": "json_object"}),
    )
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == {"ok": True}


async def test_streaming_schema_request_is_validated_then_streamed(gateway, auth, monkeypatch):
    capture(monkeypatch, replies=['{"decision": "nope"}', '{"decision": "deny", "amount_inr": 0}'])
    r = await gateway.post(
        "/v1/chat/completions",
        headers=auth,
        json=chat_body(
            "decide", response_format=RF, stream=True, stream_options={"include_usage": True}
        ),
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert json.loads(text) == {"decision": "deny", "amount_inr": 0}
    assert chunks[-1]["usage"]["total_tokens"] > 0


def test_extract_json_variants():
    assert schema.extract_json('{"a": 1}')[0] == {"a": 1}
    assert schema.extract_json('Here you go:\n```json\n{"a": 1}\n```')[0] == {"a": 1}
    assert schema.extract_json('Result: {"a": 1} hope that helps')[0] == {"a": 1}
    assert schema.extract_json("nope")[2].startswith("the reply is not valid JSON")


async def test_placeholder_note_only_when_redacted(gateway, auth, monkeypatch):
    seen = capture(monkeypatch)
    await gateway.post("/v1/chat/completions", headers=auth, json=chat_body())
    await gateway.post("/v1/chat/completions", headers=auth, json=chat_body("no personal data"))
    assert seen[0]["messages"][0]["content"] == pii.PLACEHOLDER_NOTE
    assert all(m["content"] != pii.PLACEHOLDER_NOTE for m in seen[1]["messages"])
