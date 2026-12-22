"""Production environment helper. Never prints secret values.

  init            create .env.production.local (gitignored): copies provider keys from .env,
                  generates ADMIN_TOKEN and WORKER_SECRET, leaves placeholders for the
                  Neon and Upstash URLs that you paste in.
  check           report which variables are set / missing (names only).
  push-vercel     set every production variable on the linked Vercel project (values via
                  stdin, never on the command line).
  push-github     set TOMATO_URL + WORKER_SECRET as GitHub Actions secrets (for the cron).

Usage: uv run python scripts/deploy_env.py <command>
"""

import re
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROD = ROOT / ".env.production.local"
DEV = ROOT / ".env"

# What production needs. (name, required, source/notes)
VARS = [
    ("DATABASE_URL", True, "Neon POOLED connection string (host contains -pooler)"),
    ("DATABASE_URL_DIRECT", True, "Neon DIRECT connection string (for migrations only)"),
    ("REDIS_URL", True, "Upstash Redis URL, rediss://default:<password>@<host>:6379"),
    ("GROQ_API_KEY", True, "copied from .env"),
    ("OPENROUTER_API_KEY", True, "copied from .env"),
    ("GEMINI_API_KEY", True, "copied from .env"),
    ("ADMIN_TOKEN", True, "generated"),
    ("WORKER_SECRET", True, "generated"),
    ("ENABLE_EVAL_HOOKS", True, "true: the graders' test hooks"),
    ("MOCK_PROVIDERS", False, "empty in production"),
    ("GATEWAY_URL", False, "https://<your-project>.vercel.app (set after the first deploy)"),
    ("AGENT_API_KEY", False, "written by scripts/setup_agent.py"),
]
NOT_ON_VERCEL = {"DATABASE_URL_DIRECT"}  # only used from this machine for migrations
PLACEHOLDER = "PASTE_HERE"


def parse(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def init() -> None:
    if PROD.exists():
        print(f"{PROD.name} already exists; not touching it. Run 'check' to see what's missing.")
        return
    dev = parse(DEV)
    lines = ["# Production settings. Gitignored. Paste the Neon + Upstash URLs below.", ""]
    for name, _, note in VARS:
        if name in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
            value = dev.get(name, PLACEHOLDER)
        elif name in ("ADMIN_TOKEN", "WORKER_SECRET"):
            value = secrets.token_urlsafe(32)
        elif name == "ENABLE_EVAL_HOOKS":
            value = "true"
        elif name in ("MOCK_PROVIDERS", "GATEWAY_URL", "AGENT_API_KEY"):
            value = ""
        else:
            value = PLACEHOLDER
        lines += [f"# {note}", f"{name}={value}", ""]
    PROD.write_text("\n".join(lines))
    PROD.chmod(0o600)
    print(
        f"created {PROD.name} (permissions 600). Paste DATABASE_URL, DATABASE_URL_DIRECT and "
        "REDIS_URL into it, then run: uv run python scripts/deploy_env.py check"
    )


def check() -> bool:
    env = parse(PROD)
    ok = True
    for name, required, _note in VARS:
        value = env.get(name, "")
        state = "set" if value and value != PLACEHOLDER else ("MISSING" if required else "empty")
        if state == "MISSING":
            ok = False
        hint = ""
        if name == "DATABASE_URL" and value and "-pooler" not in value:
            hint = "  <- expected the POOLED url (host has -pooler)"
        if name == "DATABASE_URL_DIRECT" and "-pooler" in value:
            hint = "  <- expected the DIRECT url (no -pooler)"
        if name == "REDIS_URL" and value and not value.startswith("rediss://"):
            hint = "  <- expected rediss:// (TLS)"
        print(f"  {name:22s} {state:8s}{hint}")
    print("ready" if ok else "fill in the MISSING values")
    return ok


def push_vercel() -> None:
    env = parse(PROD)
    if not check():
        sys.exit(1)
    for name, _, _ in VARS:
        if name in NOT_ON_VERCEL or name not in env:
            continue
        value = env[name]
        subprocess.run(
            ["vercel", "env", "rm", name, "production", "--yes"], cwd=ROOT, capture_output=True
        )
        r = subprocess.run(
            ["vercel", "env", "add", name, "production"],
            cwd=ROOT,
            input=value + "\n" if value else "\n",
            text=True,
            capture_output=True,
        )
        print(f"  {name:22s} {'ok' if r.returncode == 0 else 'FAILED: ' + r.stderr.strip()[:120]}")


def push_github() -> None:
    env = parse(PROD)
    for name, secret in (
        ("TOMATO_URL", env.get("GATEWAY_URL", "")),
        ("WORKER_SECRET", env.get("WORKER_SECRET", "")),
    ):
        if not secret:
            print(f"  {name}: no value yet (set GATEWAY_URL after the first deploy)")
            continue
        r = subprocess.run(
            ["gh", "secret", "set", name], cwd=ROOT, input=secret, text=True, capture_output=True
        )
        print(f"  {name:22s} {'ok' if r.returncode == 0 else 'FAILED: ' + r.stderr.strip()[:120]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"init": init, "check": check, "push-vercel": push_vercel, "push-github": push_github}.get(
        cmd, lambda: print(__doc__)
    )()
