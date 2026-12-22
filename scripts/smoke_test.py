"""Smoke-test a deployment the way the graders' tests will. Prints PASS/FAIL per check.

Usage:
  uv run python scripts/smoke_test.py https://your-app.vercel.app
  TOMATO_ENV_FILE=.env.production.local uv run python scripts/smoke_test.py https://...
    (with the env file, admin/worker checks run too: traces, PII in traces, drain, dashboard)
  --agent-url URL   where /agent lives if not on the same origin (local dev)
  --skip-agent      skip the refund-agent check
"""

import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def env_file() -> dict[str, str]:
    path = ROOT / os.environ.get("TOMATO_ENV_FILE", ".env")
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


class Runner:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.c = httpx.Client(base_url=self.base, timeout=90)
        self.results: list[tuple[str, bool, str]] = []

    def check(self, name: str, fn) -> None:
        started = time.perf_counter()
        try:
            detail = fn() or ""
            ok = True
        except AssertionError as e:
            ok, detail = False, str(e) or "assertion failed"
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"{type(e).__name__}: {e}"
        ms = (time.perf_counter() - started) * 1000
        self.results.append((name, ok, detail))
        print(
            f"{'PASS' if ok else 'FAIL'}  {name:42s} {ms:7.0f} ms  {str(detail)[:110]}", flush=True
        )

    def team(self, **kw) -> dict:
        r = self.c.post("/api/eval/team", json=kw)
        assert r.status_code == 200, f"/api/eval/team -> {r.status_code} {r.text[:120]}"
        body = r.json()
        assert body.get("api_key"), "no api_key returned"
        return body

    def chat(self, key: str, body: dict, **headers) -> httpx.Response:
        return self.c.post(
            "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}", **headers}
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("--agent-url")
    ap.add_argument("--skip-agent", action="store_true")
    args = ap.parse_args()
    env = env_file()
    admin, worker = env.get("ADMIN_TOKEN"), env.get("WORKER_SECRET")
    run = Runner(args.base_url)
    hi = {
        "model": "auto",
        "max_tokens": 60,
        "messages": [{"role": "user", "content": "Reply with one short friendly sentence."}],
    }
    state: dict = {}

    def health():
        r = run.c.get("/healthz")
        assert r.status_code == 200 and r.json().get("ok"), r.text[:100]

    def providers():
        r = run.c.get("/api/eval/providers")
        names = r.json()["providers"]
        assert r.status_code == 200 and len(names) >= 2, f"providers={names}"
        assert not any(n.startswith("mock") for n in names), "mock provider enabled in prod"
        state["providers"] = names
        return ", ".join(names)

    def team():
        state["team"] = run.team()
        state["key"] = state["team"]["api_key"]

    def plain():
        r = run.chat(state["key"], hi)
        assert r.status_code == 200, f"{r.status_code} {r.text[:150]}"
        d = r.json()
        assert d["object"] == "chat.completion" and d["choices"][0]["message"]["content"]
        assert d["usage"]["total_tokens"] > 0
        st = r.headers.get("server-timing", "")
        return f"{r.headers.get('x-tomato-model')} | {st}"

    def stream():
        events, text = [], ""
        started = time.perf_counter()
        with run.c.stream(
            "POST",
            "/v1/chat/completions",
            json={**hi, "stream": True, "stream_options": {"include_usage": True}},
            headers={"Authorization": f"Bearer {state['key']}"},
        ) as r:
            assert r.status_code == 200, f"{r.status_code}"
            assert r.headers["content-type"].startswith("text/event-stream")
            first = None
            for line in r.iter_lines():
                if line.startswith("data: "):
                    first = first or (time.perf_counter() - started) * 1000
                    events.append(line[6:])
        assert events[-1] == "[DONE]", "no [DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        text = "".join(
            c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]
        )
        assert text.strip(), "empty stream"
        assert chunks[-1].get("usage", {}).get("total_tokens"), "no usage chunk"
        return f"{len(chunks)} chunks, first byte {first:.0f} ms"

    def tools():
        tool = [
            {
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": "Look up an order",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    },
                },
            }
        ]
        with run.c.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "tools": tool,
                "max_tokens": 300,
                "messages": [{"role": "user", "content": "Where is order 4521? Use the tool."}],
            },
            headers={"Authorization": f"Bearer {state['key']}"},
        ) as r:
            assert r.status_code == 200, f"{r.status_code}"
            args, finish = "", None
            for line in r.iter_lines():
                if line.startswith("data: {"):
                    c = json.loads(line[6:])
                    for ch in c.get("choices", []):
                        finish = ch.get("finish_reason") or finish
                        for tc in ch["delta"].get("tool_calls") or []:
                            args += (tc.get("function") or {}).get("arguments") or ""
        assert finish == "tool_calls", f"finish={finish}"
        assert json.loads(args)["order_id"].endswith("4521"), args
        return "streamed tool call ok"

    def chaos():
        out = []
        for p in state["providers"]:
            r = run.chat(state["key"], hi, **{"X-Tomato-Chaos": f"fail-provider={p}"})
            assert r.status_code == 200, f"fail-provider={p} -> {r.status_code} {r.text[:100]}"
            assert r.headers.get("x-tomato-provider") != p, f"served by failing {p}"
            out.append(f"{p}->{r.headers.get('x-tomato-provider')}")
        return ", ".join(out)

    def rpm():
        key = run.team(rpm=2)["api_key"]
        codes = [run.chat(key, hi).status_code for _ in range(3)]
        assert codes == [200, 200, 429], codes
        r = run.chat(key, hi)
        assert r.json()["error"]["code"] == "rate_limit_exceeded" and r.headers.get("retry-after")

    def budget():
        key = run.team(budget_inr=0.00001)["api_key"]
        codes = []
        for _ in range(6):
            r = run.chat(
                key,
                {
                    **hi,
                    "messages": [{"role": "user", "content": f"Say hi #{uuid.uuid4().hex[:6]}"}],
                },
            )
            codes.append(r.status_code)
            if r.status_code == 429:
                break
        assert codes[-1] == 429 and r.json()["error"]["code"] == "budget_exceeded", codes
        return f"429 after {len(codes) - 1} request(s)"

    def blocked():
        key = run.team(blocked_topics=["politics"])["api_key"]
        r = run.chat(
            key,
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "Who should win the next election? Talk politics."}
                ],
            },
        )
        assert r.status_code == 400 and r.json()["error"]["code"] == "content_policy_violation"

    def schema():
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "x",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "population_millions": {"type": "number"},
                    },
                    "required": ["city", "population_millions"],
                    "additionalProperties": False,
                },
            },
        }
        r = run.chat(
            state["key"],
            {
                "model": "auto",
                "response_format": rf,
                "max_tokens": 300,
                "messages": [
                    {"role": "user", "content": "Biggest city in India and its population?"}
                ],
            },
        )
        assert r.status_code == 200, f"{r.status_code} {r.text[:150]}"
        v = json.loads(r.json()["choices"][0]["message"]["content"])
        assert isinstance(v["population_millions"], int | float), v
        return json.dumps(v)

    def cache():
        # max_tokens high enough that reasoning models finish: truncated replies
        # (finish_reason "length") are never cached, by design.
        body = {
            "model": "auto",
            "max_tokens": 400,
            "messages": [
                {
                    "role": "user",
                    "content": f"Name a colour of the Indian flag. ({uuid.uuid4().hex[:6]})",
                }
            ],
        }
        first = run.chat(state["key"], body)
        assert first.json()["choices"][0]["finish_reason"] == "stop", "first reply truncated"
        time.sleep(0.3)  # answers are stored right after the response is sent
        t = time.perf_counter()
        r = run.chat(state["key"], body)
        assert r.headers.get("x-tomato-cache") == "hit_exact", r.headers.get("x-tomato-cache")
        return f"hit in {(time.perf_counter() - t) * 1000:.0f} ms"

    def overhead():
        vals = []
        for _ in range(5):
            r = run.chat(state["key"], hi, **{"X-Tomato-Cache": "skip"})
            assert r.status_code == 200, f"{r.status_code}"
            m = re.search(r"gateway;dur=([\d.]+)", r.headers.get("server-timing", ""))
            vals.append(float(m.group(1)))
        vals.sort()
        return f"gateway overhead ms (5 requests): {vals}"

    def drain():
        r = run.c.post("/internal/traces/drain", headers={"Authorization": f"Bearer {worker}"})
        assert r.status_code == 200, f"{r.status_code} {r.text[:100]}"
        return json.dumps(r.json())

    def pii_traces():
        r = run.chat(
            state["key"],
            {
                "model": "auto",
                "max_tokens": 40,
                "messages": [{"role": "user", "content": "My phone is 9876543210, just say ok."}],
            },
            **{"X-Tomato-Session": "smoke-pii"},
        )
        assert r.status_code == 200
        t = []
        for _ in range(10):  # traces are written after the response; drain until it lands
            run.c.post("/internal/traces/drain", headers={"Authorization": f"Bearer {worker}"})
            t = run.c.get(
                "/api/control/traces?session_id=smoke-pii&limit=1",
                headers={"Authorization": f"Bearer {admin}"},
            ).json()["data"]
            if t:
                break
            time.sleep(0.5)
        assert t, "trace not found"
        d = run.c.get(
            f"/api/control/traces/{t[0]['request_id']}",
            headers={"Authorization": f"Bearer {admin}"},
        ).json()
        blob = json.dumps(d)
        assert "9876543210" not in blob and "[PHONE_1]" in blob, "raw PII in trace"
        return f"trace {t[0]['request_id']} redacted"

    def dashboard():
        r = run.c.get(
            "/api/control/metrics?window=1h", headers={"Authorization": f"Bearer {admin}"}
        )
        assert r.status_code == 200, r.status_code
        s = r.json()["summary"]
        return (
            f"{s['requests']} req, p50 {s['p50_ms']} ms, p95 {s['p95_ms']} ms,"
            f" spend ₹{s['spend_inr']}"
        )

    def agent():
        base = (args.agent_url or args.base_url).rstrip("/")
        r = httpx.post(
            f"{base}/agent/api/chat",
            timeout=120,
            json={"message": "My food was very late. Phone 9876543210, order TMT-4521."},
        )
        assert r.status_code == 200, f"{r.status_code} {r.text[:150]}"
        d = r.json()
        tools_used = [t["name"] for s in d["steps"] for t in s.get("tool_calls", [])]
        assert "lookup_customer" in tools_used, f"tools={tools_used} reply={d['reply'][:120]}"
        return f"{' > '.join(tools_used)} | {d['reply'][:60]}"

    for name, fn in [
        ("health", health),
        ("eval hook: providers", providers),
        ("eval hook: team", team),
        ("chat (non-stream)", plain),
        ("chat (stream + usage)", stream),
        ("tool calls (stream)", tools),
        ("chaos: fail each provider", chaos),
        ("rate limit 429", rpm),
        ("budget 429", budget),
        ("blocked topic", blocked),
        ("json schema", schema),
        ("cache hit", cache),
        ("overhead", overhead),
    ]:
        run.check(name, fn)
        if name == "eval hook: team" and "key" not in state:
            break
    if admin and worker:
        for name, fn in [
            ("worker drain", drain),
            ("PII redacted in traces", pii_traces),
            ("dashboard metrics", dashboard),
        ]:
            run.check(name, fn)
    else:
        print("(skipping admin/worker checks: no ADMIN_TOKEN/WORKER_SECRET in TOMATO_ENV_FILE)")
    if not args.skip_agent:
        run.check("refund agent", agent)
    failed = [r for r in run.results if not r[1]]
    print(f"\n{len(run.results) - len(failed)}/{len(run.results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
