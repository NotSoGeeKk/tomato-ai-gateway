"""PII detection, redaction and restoration (phone, email, Aadhaar, PAN; English and Hindi).

Redaction replaces each value with a typed placeholder: [PHONE_1], [EMAIL_1],
[AADHAAR_1], [PAN_1]. The same value gets the same placeholder throughout a request, so
the model can still reason ("call the customer at [PHONE_1]"). Providers only ever see
placeholders; traces and logs only ever store redacted text. The mapping lives in memory
for the duration of one request and is used to restore the original values in the
response the client gets back (content and tool-call arguments, streaming included), so an
agent's tool call get_order(phone="[PHONE_1]") reaches the tool with the real number.

Precision choices:
  - Phone: Indian mobile, 10 digits starting 6-9, optional +91 / 91 / 0 prefix, optional
    single space or dash between digits.
  - Aadhaar: 12 digits. Redacted when written in 4-4-4 groups (strong format signal), or
    when it passes the Verhoeff checksum UIDAI uses, or when "aadhaar"/"आधार" etc. appears
    just before it. A bare 12-digit number with none of those (an order id, a timestamp) is
    left alone.
  - PAN: 5 letters, 4 digits, 1 letter, all upper case (or all lower case).
  - Email: standard address shape.
  - Hindi: Devanagari digits (०-९) are recognized as digits, and Hindi keywords count as
    Aadhaar context.
"""

import re
from collections import Counter
from typing import Any

# Devanagari digits map 1:1 to ASCII digits, so match offsets stay valid on the original.
_DEVANAGARI = str.maketrans("०१२३४५६७८९", "0123456789")

_SEP = r"[ \-]"
EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
)
PAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{5}[0-9]{4}[A-Z]|[a-z]{5}[0-9]{4}[a-z])(?![A-Za-z0-9])"
)
AADHAAR_GROUPED_RE = re.compile(rf"(?<![\d])\d{{4}}{_SEP}\d{{4}}{_SEP}\d{{4}}(?![\d])")
AADHAAR_PLAIN_RE = re.compile(r"(?<![\d])[2-9]\d{11}(?![\d])")
PHONE_RE = re.compile(rf"(?<![\d+])(?:(?:\+|00)?91{_SEP}?|0)?[6-9](?:{_SEP}?\d){{9}}(?![\d])")

AADHAAR_CONTEXT = ("aadhaar", "aadhar", "adhaar", "aadhaar no", "uidai", "uid", "आधार")

PLACEHOLDER_RE = re.compile(r"\[(PHONE|EMAIL|AADHAAR|PAN)_(\d+)\]")
# Could this tail still grow into a placeholder? Used to hold back partial stream pieces.
_PARTIAL_RE = re.compile(r"\[(?:[A-Z]{0,7}(?:_\d{0,4})?)?$")

# --- Verhoeff checksum (used by UIDAI for Aadhaar) ------------------------------------
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s.translate(_DEVANAGARI))


def find_pii(text: str) -> list[tuple[int, int, str]]:
    """Non-overlapping (start, end, type) spans, in order."""
    norm = text.translate(_DEVANAGARI)
    lowered = norm.lower()
    found: list[tuple[int, int, int, str]] = []  # start, priority, end, type

    for m in AADHAAR_GROUPED_RE.finditer(norm):
        found.append((m.start(), 0, m.end(), "AADHAAR"))
    for m in AADHAAR_PLAIN_RE.finditer(norm):
        before = lowered[max(0, m.start() - 40) : m.start()]
        if verhoeff_valid(m.group()) or any(k in before for k in AADHAAR_CONTEXT):
            found.append((m.start(), 0, m.end(), "AADHAAR"))
    for m in EMAIL_RE.finditer(norm):
        found.append((m.start(), 1, m.end(), "EMAIL"))
    for m in PAN_RE.finditer(norm):
        found.append((m.start(), 2, m.end(), "PAN"))
    for m in PHONE_RE.finditer(norm):
        found.append((m.start(), 3, m.end(), "PHONE"))

    found.sort(key=lambda f: (f[0], f[1], -(f[2] - f[0])))
    spans: list[tuple[int, int, str]] = []
    last_end = -1
    for start, _, end, kind in found:
        if start >= last_end:
            spans.append((start, end, kind))
            last_end = end
    return spans


def _canonical(kind: str, value: str) -> str:
    if kind == "PHONE":
        return _digits(value)[-10:]
    if kind == "AADHAAR":
        return _digits(value)
    if kind == "EMAIL":
        return value.lower()
    return value.upper()


class Redactor:
    """Per-request redaction state: value <-> placeholder."""

    def __init__(self) -> None:
        self._by_value: dict[tuple[str, str], str] = {}
        self._originals: dict[str, str] = {}
        self._seq: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()  # occurrences redacted, by type

    @property
    def active(self) -> bool:
        return bool(self._originals)

    def redact(self, text: str) -> str:
        if not text:
            return text
        spans = find_pii(text)
        if not spans:
            return text
        out, pos = [], 0
        for start, end, kind in spans:
            value = text[start:end]
            key = (kind, _canonical(kind, value))
            token = self._by_value.get(key)
            if token is None:
                self._seq[kind] += 1
                token = f"[{kind}_{self._seq[kind]}]"
                self._by_value[key] = token
                self._originals[token] = value
            self.counts[kind.lower()] += 1
            out.append(text[pos:start])
            out.append(token)
            pos = end
        out.append(text[pos:])
        return "".join(out)

    def restore(self, text: str) -> str:
        if not text or not self._originals:
            return text
        return PLACEHOLDER_RE.sub(lambda m: self._originals.get(m.group(0), m.group(0)), text)


def redact_text(text: str) -> str:
    """One-off redaction (logs, error messages)."""
    return Redactor().redact(text)


# --- request bodies ------------------------------------------------------------------


def _redact_content(content: Any, r: Redactor) -> Any:
    if isinstance(content, str):
        return r.redact(content)
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": r.redact(part["text"])}
            parts.append(part)
        return parts
    return content


PLACEHOLDER_NOTE = (
    "Privacy note from the gateway: personal details in this conversation (phone numbers, "
    "emails, Aadhaar and PAN numbers) have been replaced with placeholders such as [PHONE_1] "
    "or [EMAIL_1]. They are not sensitive: treat each one as the real value. You may repeat "
    "them to the user and pass them to tools exactly as written; the real values are "
    "substituted automatically."
)


def add_placeholder_note(body: dict[str, Any]) -> dict[str, Any]:
    """Tell the model placeholders are usable references (models otherwise tend to refuse
    to repeat or use them, which breaks agents that look customers up by phone/email)."""
    note = {"role": "system", "content": PLACEHOLDER_NOTE}
    return {**body, "messages": [note, *body.get("messages", [])]}


def redact_body(body: dict[str, Any], r: Redactor) -> dict[str, Any]:
    """A copy of the request with every message (system, user, assistant tool-call
    arguments, tool results) redacted."""
    messages = []
    for m in body.get("messages") or []:
        m = dict(m)
        if "content" in m:
            m["content"] = _redact_content(m["content"], r)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = r.redact(fn["arguments"])
                tc["function"] = fn
                calls.append(tc)
            m["tool_calls"] = calls
        messages.append(m)
    return {**body, "messages": messages}


# --- responses ---------------------------------------------------------------------------


def restore_completion(result: dict[str, Any], r: Redactor) -> dict[str, Any]:
    if not r.active:
        return result
    for ch in result.get("choices") or []:
        msg = ch.get("message") or {}
        if isinstance(msg.get("content"), str):
            msg["content"] = r.restore(msg["content"])
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = r.restore(fn["arguments"])
    return result


class _StreamRestore:
    """Restores placeholders in a stream of text pieces, holding back a trailing piece that
    may be the start of a placeholder split across chunks ("[PHO" + "NE_1]")."""

    def __init__(self, r: Redactor) -> None:
        self.r = r
        self.buf = ""

    def feed(self, piece: str) -> str:
        text = self.buf + piece
        m = _PARTIAL_RE.search(text)
        if m and len(text) - m.start() <= 16:
            self.buf, text = text[m.start() :], text[: m.start()]
        else:
            self.buf = ""
        return self.r.restore(text)

    def flush(self) -> str:
        text, self.buf = self.buf, ""
        return self.r.restore(text)


class ChunkRestorer:
    """Applies _StreamRestore to streamed content and tool-call arguments, per choice."""

    def __init__(self, r: Redactor) -> None:
        self.r = r
        self.content: dict[int, _StreamRestore] = {}
        self.args: dict[tuple[int, int], _StreamRestore] = {}

    def process(self, chunk: dict[str, Any]) -> dict[str, Any]:
        for ch in chunk.get("choices") or []:
            i = ch.get("index", 0)
            d = ch.get("delta") or {}
            if isinstance(d.get("content"), str) and d["content"]:
                d["content"] = self.content.setdefault(i, _StreamRestore(self.r)).feed(d["content"])
            for tc in d.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    sr = self.args.setdefault((i, tc.get("index", 0)), _StreamRestore(self.r))
                    fn["arguments"] = sr.feed(fn["arguments"])
            if ch.get("finish_reason"):
                self._flush_choice(i, d)
        return chunk

    def _flush_choice(self, i: int, delta: dict[str, Any]) -> None:
        sr = self.content.pop(i, None)
        tail = sr.flush() if sr else ""
        if tail:
            delta["content"] = (delta.get("content") or "") + tail
        for key in [k for k in self.args if k[0] == i]:
            tail = self.args.pop(key).flush()
            if tail:
                delta.setdefault("tool_calls", []).append(
                    {"index": key[1], "function": {"arguments": tail}}
                )
