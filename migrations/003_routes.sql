-- 003: named routes with their own routing policy (per-route policy)

create table routes (
    id          uuid primary key default gen_random_uuid(),
    team_id     uuid references teams (id) on delete cascade,  -- NULL = global route
    name        text not null check (name ~ '^[a-z0-9][a-z0-9._-]{0,63}$'),
    policy      text not null check (policy in ('cheapest', 'fastest', 'quality', 'ordered')),
    -- Optional allowlist of model ids. With policy 'ordered' it is the exact fallback chain.
    models      text[] not null default '{}',
    created_at  timestamptz not null default now(),
    updated_at  timestamptz not null default now(),
    constraint routes_team_name_key unique nulls not distinct (team_id, name),
    constraint routes_ordered_needs_models check (policy <> 'ordered' or cardinality(models) > 0)
);
