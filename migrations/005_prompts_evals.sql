-- 005: prompt registry (versions + labels) and evals (datasets, runs, results)

create table prompts (
    id          uuid primary key default gen_random_uuid(),
    team_id     uuid not null references teams (id) on delete cascade,
    name        text not null check (name ~ '^[a-z0-9][a-z0-9._-]{0,63}$'),
    description text not null default '',
    created_at  timestamptz not null default now(),
    constraint prompts_team_name_key unique (team_id, name)
);

-- Versions are immutable once created.
create table prompt_versions (
    id          uuid primary key default gen_random_uuid(),
    prompt_id   uuid not null references prompts (id) on delete cascade,
    version     integer not null check (version > 0),
    messages    jsonb not null,               -- [{"role", "content"}] with {{variable}} slots
    variables   text[] not null default '{}', -- required variables (detected from messages)
    params      jsonb not null default '{}',  -- defaults: temperature, max_tokens, response_format
    model       text,                          -- default model when the request says "auto"
    note        text not null default '',
    created_at  timestamptz not null default now(),
    constraint prompt_versions_key unique (prompt_id, version)
);

-- A label ("production", "staging", ...) points at one version. Promotion = moving it.
create table prompt_labels (
    prompt_id   uuid not null references prompts (id) on delete cascade,
    label       text not null check (label ~ '^[a-z][a-z0-9_-]{0,31}$'),
    version     integer not null,
    updated_at  timestamptz not null default now(),
    primary key (prompt_id, label)
);

create table prompt_label_events (
    id            bigserial primary key,
    prompt_id     uuid not null references prompts (id) on delete cascade,
    label         text not null,
    from_version  integer,
    to_version    integer not null,
    actor         text not null default 'admin',
    reason        text not null default '',
    created_at    timestamptz not null default now()
);

create table eval_datasets (
    id          uuid primary key default gen_random_uuid(),
    team_id     uuid not null references teams (id) on delete cascade,
    name        text not null,
    description text not null default '',
    scorer      jsonb not null default '{"type": "contains"}',
    created_at  timestamptz not null default now(),
    constraint eval_datasets_team_name_key unique (team_id, name)
);

create table eval_cases (
    id          uuid primary key default gen_random_uuid(),
    dataset_id  uuid not null references eval_datasets (id) on delete cascade,
    position    integer not null,
    variables   jsonb not null default '{}',   -- prompt template variables
    messages    jsonb not null default '[]',   -- optional extra turns after the template
    expected    jsonb,                         -- what the scorer compares against
    scorer      jsonb,                         -- per-case override
    created_at  timestamptz not null default now()
);
create index eval_cases_dataset_idx on eval_cases (dataset_id, position);

create table eval_runs (
    id           uuid primary key default gen_random_uuid(),
    team_id      uuid not null references teams (id) on delete cascade,
    dataset_id   uuid not null references eval_datasets (id) on delete cascade,
    prompt_id    uuid not null references prompts (id) on delete cascade,
    versions     integer[] not null,
    models       text[] not null,
    status       text not null default 'queued'
                 check (status in ('queued', 'running', 'done', 'failed')),
    summary      jsonb,
    error        text,
    created_at   timestamptz not null default now(),
    started_at   timestamptz,
    finished_at  timestamptz
);

-- One row per (case, version, model): the work queue and the results table in one.
create table eval_results (
    id           uuid primary key default gen_random_uuid(),
    run_id       uuid not null references eval_runs (id) on delete cascade,
    case_id      uuid not null references eval_cases (id) on delete cascade,
    version      integer not null,
    model        text not null,
    status       text not null default 'pending'
                 check (status in ('pending', 'running', 'done', 'error')),
    claimed_at   timestamptz,
    attempts     integer not null default 0,
    output       text,
    served_model text,
    score        real,
    passed       boolean,
    detail       text,
    latency_ms   real,
    cost_inr     numeric(14, 6),
    judge_cost_inr numeric(14, 6),
    total_tokens integer,
    request_id   text,
    error        text,
    finished_at  timestamptz,
    constraint eval_results_key unique (run_id, case_id, version, model)
);
create index eval_results_queue_idx on eval_results (run_id, status);
