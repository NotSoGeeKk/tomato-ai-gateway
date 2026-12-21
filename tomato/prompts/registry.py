"""Prompt registry: versioned templates with {{variables}}, labels, promotion.

- A version is immutable: messages (with {{variable}} slots), default params, default model.
- A label ("production", "staging", ...) points at a version. Promoting = moving the label,
  recorded in prompt_label_events (who, from, to, why). Rollback = promote the old version.
- The gateway resolves name + label per request. Label lookups are cached in-process for
  PROMPT_LABEL_CACHE_S (5 s), so a promotion reaches every instance within 5 s with no
  deploy. Versions never change, so they are cached for longer.
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from tomato.errors import APIError, invalid_request
from tomato.resources import pg_pool

PROMPT_LABEL_CACHE_S = 5.0
_VERSION_CACHE_S = 300.0
VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
DEFAULT_LABEL = "production"
ALLOWED_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "response_format",
        "stop",
        "seed",
        "reasoning_effort",
        "tools",
        "tool_choice",
    }
)


@dataclass(frozen=True)
class PromptVersion:
    prompt_id: str
    name: str
    version: int
    messages: list[dict[str, Any]]
    variables: tuple[str, ...]
    params: dict[str, Any]
    model: str | None


_label_cache: dict[tuple[str, str, str], tuple[float, int]] = {}
_version_cache: dict[tuple[str, str, int], tuple[float, PromptVersion]] = {}


def clear_caches() -> None:
    _label_cache.clear()
    _version_cache.clear()


def detect_variables(messages: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for m in messages:
        content = m.get("content")
        texts = (
            [content]
            if isinstance(content, str)
            else [p.get("text", "") for p in content or [] if isinstance(p, dict)]
        )
        for t in texts:
            for v in VAR_RE.findall(t or ""):
                if v not in seen:
                    seen.append(v)
    return seen


def _fmt(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def render(pv: PromptVersion, variables: dict[str, Any]) -> list[dict[str, Any]]:
    missing = [v for v in pv.variables if v not in variables]
    if missing:
        raise invalid_request(
            f"Prompt '{pv.name}' v{pv.version} needs variables: {', '.join(missing)}.",
            "prompt.variables",
        )

    def sub(text: str) -> str:
        return VAR_RE.sub(lambda m: _fmt(variables.get(m.group(1), m.group(0))), text)

    out = []
    for m in pv.messages:
        m = dict(m)
        if isinstance(m.get("content"), str):
            m["content"] = sub(m["content"])
        elif isinstance(m.get("content"), list):
            m["content"] = [
                {**p, "text": sub(p["text"])} if isinstance(p, dict) and "text" in p else p
                for p in m["content"]
            ]
        out.append(m)
    return out


def validate_template(messages: Any, params: Any) -> None:
    if not isinstance(messages, list) or not messages:
        raise invalid_request("'messages' must be a non-empty array.", "messages")
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
        ):
            raise invalid_request(
                f"messages[{i}] needs a system/user/assistant role.", f"messages.{i}"
            )
        if not isinstance(m.get("content"), str | list):
            raise invalid_request(f"messages[{i}].content must be text.", f"messages.{i}")
    if not isinstance(params, dict):
        raise invalid_request("'params' must be an object.", "params")
    unknown = set(params) - ALLOWED_PARAMS
    if unknown:
        raise invalid_request(f"Unsupported params: {', '.join(sorted(unknown))}.", "params")


def _row_to_version(name: str, r) -> PromptVersion:
    messages = r["messages"]
    params = r["params"]
    return PromptVersion(
        prompt_id=str(r["prompt_id"]),
        name=name,
        version=r["version"],
        messages=json.loads(messages) if isinstance(messages, str) else messages,
        variables=tuple(r["variables"]),
        params=json.loads(params) if isinstance(params, str) else params,
        model=r["model"],
    )


async def resolve(
    team_id: str, name: str, *, version: int | None = None, label: str | None = None
) -> PromptVersion:
    """The version a request should use: explicit version, else label (default production)."""
    now = time.monotonic()
    pool = await pg_pool.get()
    if version is None:
        label = label or DEFAULT_LABEL
        hit = _label_cache.get((team_id, name, label))
        if hit and hit[0] > now:
            version = hit[1]
        else:
            version = await pool.fetchval(
                """
                select l.version from prompt_labels l join prompts p on p.id = l.prompt_id
                where p.team_id = $1::uuid and p.name = $2 and l.label = $3
                """,
                team_id,
                name,
                label,
            )
            if version is None:
                raise APIError(
                    404,
                    f"Prompt '{name}' has no '{label}' label (or doesn't exist).",
                    "not_found_error",
                    "prompt_not_found",
                    "prompt",
                )
            _label_cache[(team_id, name, label)] = (now + PROMPT_LABEL_CACHE_S, version)
    cached = _version_cache.get((team_id, name, version))
    if cached and cached[0] > now:
        return cached[1]
    row = await pool.fetchrow(
        """
        select v.* from prompt_versions v join prompts p on p.id = v.prompt_id
        where p.team_id = $1::uuid and p.name = $2 and v.version = $3
        """,
        team_id,
        name,
        version,
    )
    if row is None:
        raise APIError(
            404,
            f"Prompt '{name}' v{version} not found.",
            "not_found_error",
            "prompt_not_found",
            "prompt",
        )
    pv = _row_to_version(name, row)
    if len(_version_cache) > 2048:
        _version_cache.clear()
    _version_cache[(team_id, name, version)] = (now + _VERSION_CACHE_S, pv)
    return pv


# --- admin operations ------------------------------------------------------------------


async def create_prompt(team_id: str, name: str, description: str = "") -> dict:
    pool = await pg_pool.get()
    if await pool.fetchval("select 1 from teams where id = $1::uuid", team_id) is None:
        raise APIError(404, "Team not found.", "not_found_error")
    row = await pool.fetchrow(
        "insert into prompts (team_id, name, description) values ($1::uuid, $2, $3)"
        " on conflict on constraint prompts_team_name_key do nothing returning id",
        team_id,
        name,
        description,
    )
    if row is None:
        raise APIError(
            409,
            f"Prompt '{name}' already exists for this team.",
            "invalid_request_error",
            "conflict",
        )
    return {"id": str(row["id"]), "team_id": team_id, "name": name, "description": description}


async def add_version(
    prompt_id: str,
    messages: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
    model: str | None = None,
    note: str = "",
    label: str | None = None,
) -> dict:
    params = params or {}
    validate_template(messages, params)
    variables = detect_variables(messages)
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        if (
            await conn.fetchval("select 1 from prompts where id = $1::uuid for update", prompt_id)
            is None
        ):
            raise APIError(404, "Prompt not found.", "not_found_error")
        version = await conn.fetchval(
            "select coalesce(max(version), 0) + 1 from prompt_versions where prompt_id = $1::uuid",
            prompt_id,
        )
        await conn.execute(
            "insert into prompt_versions (prompt_id, version, messages, variables, params, model,"
            " note) values ($1::uuid, $2, $3::jsonb, $4, $5::jsonb, $6, $7)",
            prompt_id,
            version,
            json.dumps(messages),
            variables,
            json.dumps(params),
            model,
            note,
        )
    if label:
        await set_label(prompt_id, label, version, reason=f"created v{version}")
    return {"prompt_id": prompt_id, "version": version, "variables": variables}


async def set_label(
    prompt_id: str, label: str, version: int, actor: str = "admin", reason: str = ""
) -> dict:
    """Point a label at a version (promotion / rollback). Takes effect within 5 s."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", label):
        raise invalid_request("Label must be lowercase letters, digits, - or _.", "label")
    pool = await pg_pool.get()
    async with pool.acquire() as conn, conn.transaction():
        exists = await conn.fetchval(
            "select 1 from prompt_versions where prompt_id = $1::uuid and version = $2",
            prompt_id,
            version,
        )
        if exists is None:
            raise APIError(404, f"Version {version} does not exist.", "not_found_error")
        previous = await conn.fetchval(
            "select version from prompt_labels where prompt_id = $1::uuid and label = $2"
            " for update",
            prompt_id,
            label,
        )
        await conn.execute(
            "insert into prompt_labels (prompt_id, label, version) values ($1::uuid, $2, $3)"
            " on conflict (prompt_id, label) do update set version = excluded.version,"
            " updated_at = now()",
            prompt_id,
            label,
            version,
        )
        await conn.execute(
            "insert into prompt_label_events (prompt_id, label, from_version, to_version, actor,"
            " reason) values ($1::uuid, $2, $3, $4, $5, $6)",
            prompt_id,
            label,
            previous,
            version,
            actor,
            reason,
        )
    return {
        "prompt_id": prompt_id,
        "label": label,
        "version": version,
        "previous": previous,
        "effective_within_s": PROMPT_LABEL_CACHE_S,
    }


async def get_prompt(prompt_id: str) -> dict:
    pool = await pg_pool.get()
    p = await pool.fetchrow("select * from prompts where id = $1::uuid", prompt_id)
    if p is None:
        raise APIError(404, "Prompt not found.", "not_found_error")
    versions = await pool.fetch(
        "select * from prompt_versions where prompt_id = $1::uuid order by version", prompt_id
    )
    labels = await pool.fetch(
        "select label, version, updated_at from prompt_labels where prompt_id = $1::uuid",
        prompt_id,
    )
    events = await pool.fetch(
        "select * from prompt_label_events where prompt_id = $1::uuid order by id desc limit 50",
        prompt_id,
    )
    return {
        "id": str(p["id"]),
        "team_id": str(p["team_id"]),
        "name": p["name"],
        "description": p["description"],
        "labels": {r["label"]: r["version"] for r in labels},
        "versions": [
            {
                "version": v["version"],
                "messages": json.loads(v["messages"]),
                "variables": list(v["variables"]),
                "params": json.loads(v["params"]),
                "model": v["model"],
                "note": v["note"],
                "created_at": v["created_at"].isoformat(),
            }
            for v in versions
        ],
        "history": [
            {
                "label": e["label"],
                "from": e["from_version"],
                "to": e["to_version"],
                "actor": e["actor"],
                "reason": e["reason"],
                "at": e["created_at"].isoformat(),
            }
            for e in events
        ],
    }


async def list_prompts(team_id: str | None = None) -> list[dict]:
    pool = await pg_pool.get()
    rows = await pool.fetch(
        """
        select p.id, p.team_id, p.name, p.description, t.name as team_name,
               (select max(version) from prompt_versions v where v.prompt_id = p.id) as latest,
               coalesce((select jsonb_object_agg(label, version) from prompt_labels l
                         where l.prompt_id = p.id), '{}') as labels
        from prompts p join teams t on t.id = p.team_id
        where $1::uuid is null or p.team_id = $1::uuid
        order by t.name, p.name
        """,
        team_id,
    )
    return [
        {
            "id": str(r["id"]),
            "team_id": str(r["team_id"]),
            "team_name": r["team_name"],
            "name": r["name"],
            "description": r["description"],
            "latest_version": r["latest"],
            "labels": json.loads(r["labels"]) if isinstance(r["labels"], str) else r["labels"],
        }
        for r in rows
    ]
