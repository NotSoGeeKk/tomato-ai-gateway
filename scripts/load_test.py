"""Load test: N concurrent streaming chat completions through the gateway.

Measures what G2 asks for: gateway overhead with provider time excluded, at 50 concurrent
streams. Overhead comes from the server's own traces (latency to the last byte minus time
spent waiting on the provider), not from the client, so network distance to the server
doesn't pollute it. The client side reports time to first byte and total stream time.

The provider is the mock (token-by-token streaming with realistic delays): real providers
would measure their rate limits, not the gateway. On production it runs as a pinned-only
mock (MOCK_PINNED_ONLY), invisible to routing and to the graders' chaos tests.

Usage:
  TOMATO_ENV_FILE=.env.production.local uv run python scripts/load_test.py \\
      https://tomato-ai-gateway-onjx.onrender.com --model loadtest/mock-1
  uv run python scripts/load_test.py http://localhost:8020 --model mock/mock-1   (local)
Options: --concurrency 50 --requests 1000 --words 40
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomato.config import get_settings  # noqa: E402


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


PACING: dict = {}  # filled from --ttft-ms / --token-delay-ms


async def one(client, key, session, model, words, results):
    prompt = " ".join(["word"] * words) + f" {uuid.uuid4().hex[:6]}"
    started = time.perf_counter()
    first = None
    chunks = 0
    try:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": prompt}],
                **PACING,
            },
            headers={
                "Authorization": f"Bearer {key}",
                "X-Tomato-Session": session,
                "X-Tomato-Cache": "skip",
            },
        ) as r:
            if r.status_code != 200:
                await r.aread()
                results.append({"ok": False, "status": r.status_code})
                return
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    if first is None:
                        first = time.perf_counter()
                    if line == "data: [DONE]":
                        break
                    chunks += 1
        results.append(
            {
                "ok": True,
                "ttfb": (first - started) * 1000,
                "total": (time.perf_counter() - started) * 1000,
                "chunks": chunks,
            }
        )
    except Exception as e:  # noqa: BLE001
        results.append({"ok": False, "status": type(e).__name__})


async def run(base, model, concurrency, total, words, session, key):
    results: list[dict] = []
    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=120, limits=limits) as client:
        # warm-up (not measured): connections, pools, scripts
        await asyncio.gather(
            *(
                one(client, key, session + "-warmup", model, words, [])
                for _ in range(min(concurrency, 20))
            )
        )
        queue = iter(range(total))

        async def worker():
            for _ in queue:
                await one(client, key, session, model, words, results)

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - started
    return results, elapsed


async def server_stats(session: str, expected: int) -> dict:
    import asyncpg

    conn = await asyncpg.connect(get_settings().database_url, statement_cache_size=0)
    try:
        deadline = time.monotonic() + 60
        n = 0
        while time.monotonic() < deadline:  # traces land asynchronously (drained every few s)
            n = await conn.fetchval("select count(*) from traces where session_id = $1", session)
            if n >= expected:
                break
            await asyncio.sleep(2)
        rows = await conn.fetch(
            "select overhead_ms, latency_ms, provider_ms, ttft_ms, status from traces"
            " where session_id = $1",
            session,
        )
    finally:
        await conn.close()
    ok = [r for r in rows if r["status"] == "ok"]
    return {
        "traced": len(rows),
        "overhead": [float(r["overhead_ms"]) for r in ok],
        "latency": [float(r["latency_ms"]) for r in ok],
        "provider": [float(r["provider_ms"]) for r in ok],
        "ttft": [float(r["ttft_ms"]) for r in ok if r["ttft_ms"] is not None],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("--model", default="mock/mock-1")
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--words", type=int, default=40)
    ap.add_argument("--target-p95-ms", type=float, default=50.0)
    ap.add_argument("--ttft-ms", type=float, help="mock time to first token")
    ap.add_argument("--token-delay-ms", type=float, help="mock delay per streamed chunk")
    args = ap.parse_args()
    if args.ttft_ms is not None or args.token_delay_ms is not None:
        PACING["mock"] = {
            k: v
            for k, v in (("ttft_ms", args.ttft_ms), ("token_delay_ms", args.token_delay_ms))
            if v is not None
        }
    base = args.base_url.rstrip("/")

    created = httpx.post(f"{base}/api/eval/team", json={"rpm": 1_000_000}, timeout=60).json()
    # Guard: never put load on a real provider. If the model isn't served by its own
    # (mock) provider, e.g. the host lacks MOCK_PROVIDERS, routing would fall back to a
    # real one. Check one request first and abort.
    probe = httpx.post(
        f"{base}/v1/chat/completions",
        json={"model": args.model, "messages": [{"role": "user", "content": "probe"}]},
        headers={"Authorization": f"Bearer {created['api_key']}", "X-Tomato-Cache": "skip"},
        timeout=60,
    )
    served_by = probe.headers.get("x-tomato-provider")
    if probe.status_code != 200 or served_by != args.model.split("/", 1)[0]:
        print(
            f"ABORT: {args.model} was served by {served_by!r} (HTTP {probe.status_code}); "
            "enable the mock provider on the server first (MOCK_PROVIDERS)."
        )
        return 2
    session = f"loadtest-{uuid.uuid4().hex[:8]}"
    print(
        f"target {base} | model {args.model} | {args.concurrency} concurrent streams | "
        f"{args.requests} requests | pacing {PACING.get('mock', 'server default')} | "
        f"session {session}",
        flush=True,
    )
    results, elapsed = asyncio.run(
        run(
            base,
            args.model,
            args.concurrency,
            args.requests,
            args.words,
            session,
            created["api_key"],
        )
    )
    ok = [r for r in results if r["ok"]]
    errors: dict = {}
    for r in results:
        if not r["ok"]:
            errors[str(r["status"])] = errors.get(str(r["status"]), 0) + 1
    srv = asyncio.run(server_stats(session, len(ok)))
    ttfb = [r["ttfb"] for r in ok]
    total = [r["total"] for r in ok]
    ov = srv["overhead"]

    def row(name, v, unit="ms"):
        return (
            f"| {name} | {pct(v, 50):.1f} | {pct(v, 95):.1f} | {pct(v, 99):.1f} | "
            f"{max(v) if v else float('nan'):.1f} | {unit} |"
        )

    print()
    print(
        f"requests ok {len(ok)}/{len(results)}, errors {errors or 'none'}, "
        f"{len(ok) / elapsed:.1f} req/s over {elapsed:.1f} s, "
        f"avg {statistics.mean(r['chunks'] for r in ok):.0f} chunks/stream, "
        f"{srv['traced']} traced"
    )
    print()
    print("| metric | p50 | p95 | p99 | max | unit |")
    print("|---|---|---|---|---|---|")
    print(row("**gateway overhead** (server, provider time excluded)", ov))
    print(row("provider time (mock stream)", srv["provider"]))
    print(row("server latency to last byte", srv["latency"]))
    print(row("client time to first byte", ttfb))
    print(row("client total stream time", total))
    passed = bool(ov) and pct(ov, 95) < args.target_p95_ms and len(ok) == len(results)
    print()
    print(
        f"{'PASS' if passed else 'FAIL'}: gateway overhead p95 {pct(ov, 95):.1f} ms "
        f"(target < {args.target_p95_ms:.0f} ms), errors {len(results) - len(ok)}"
    )
    print(json.dumps({"session": session}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
