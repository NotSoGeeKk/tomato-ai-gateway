-- 004: semantic response cache (pgvector)

create extension if not exists vector;

create table semantic_cache (
    id           uuid primary key default gen_random_uuid(),
    team_id      uuid not null references teams (id) on delete cascade,
    -- Hash of everything that must match EXACTLY: requested model/route, every message
    -- before the last user turn (system prompt, tool results...), tools, output format,
    -- sampling parameters.
    scope_hash   text not null,
    prompt_hash  text not null,            -- normalized last user message (exact-match key)
    prompt_text  text not null,            -- last user message, PII-redacted
    entities     text not null,            -- numbers / ids / names / negation fingerprint
    embedding    vector(768) not null,
    response     jsonb not null,           -- PII-redacted assistant message + finish_reason
    model        text not null,
    usage        jsonb,
    hits         integer not null default 0,
    created_at   timestamptz not null default now(),
    last_hit_at  timestamptz,
    expires_at   timestamptz not null,
    constraint semantic_cache_key unique (team_id, scope_hash, prompt_hash)
);

-- Lookups filter by team + scope, then rank that (small) partition by exact cosine
-- distance. Exact ranking means no approximate-index recall misses inside a partition.
create index semantic_cache_lookup_idx on semantic_cache (team_id, scope_hash, expires_at);
create index semantic_cache_expiry_idx on semantic_cache (expires_at);
