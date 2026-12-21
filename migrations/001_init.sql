-- 001: teams and API keys (control plane core)

create table teams (
    id                uuid primary key default gen_random_uuid(),
    name              text not null unique,
    routing_policy    text not null default 'cheapest'
                      check (routing_policy in ('cheapest', 'fastest', 'quality')),
    -- Budgets: NULL means unlimited.
    budget_inr        numeric(14, 4),
    token_budget      bigint,
    budget_period     text not null default 'month'
                      check (budget_period in ('day', 'month', 'total')),
    blocked_topics    text[] not null default '{}',
    -- Semantic cache settings (used from M4).
    cache_enabled     boolean not null default true,
    cache_threshold   real not null default 0.95 check (cache_threshold > 0 and cache_threshold <= 1),
    cache_ttl_seconds integer not null default 3600 check (cache_ttl_seconds > 0),
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now()
);

create table api_keys (
    id          uuid primary key default gen_random_uuid(),
    team_id     uuid not null references teams (id) on delete cascade,
    name        text not null default 'default',
    key_prefix  text not null,               -- first chars, shown in the UI
    key_hash    text not null unique,        -- sha256 hex of the full key
    rpm         integer not null check (rpm > 0),
    created_at  timestamptz not null default now(),
    revoked_at  timestamptz
);

create index api_keys_team_id_idx on api_keys (team_id);
