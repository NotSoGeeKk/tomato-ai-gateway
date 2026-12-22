-- 008: shadow traffic. A sample of real requests is replayed against a candidate model in
-- the background, and the two answers are compared.

create table shadow_configs (
    id              uuid primary key default gen_random_uuid(),
    team_id         uuid references teams (id) on delete cascade,  -- NULL = every team
    candidate_model text not null,
    sample_rate     real not null check (sample_rate > 0 and sample_rate <= 1),
    judge_rate      real not null default 0.2 check (judge_rate >= 0 and judge_rate <= 1),
    judge_model     text,
    max_daily       integer not null default 200 check (max_daily > 0),
    enabled         boolean not null default true,
    note            text not null default '',
    created_at      timestamptz not null default now()
);

create table shadow_results (
    id                   uuid primary key default gen_random_uuid(),
    config_id            uuid not null references shadow_configs (id) on delete cascade,
    request_id           text not null,           -- the primary request (its trace)
    team_id              uuid,
    primary_model        text not null,
    candidate_model      text not null,
    prompt_preview       text not null default '', -- PII-redacted
    primary_output       text,                     -- PII-redacted
    candidate_output     text,                     -- PII-redacted space (same placeholders)
    primary_latency_ms   real,
    candidate_latency_ms real,
    primary_cost_inr     numeric(14, 6),
    candidate_cost_inr   numeric(14, 6),
    primary_tokens       integer,
    candidate_tokens     integer,
    similarity           real,                     -- cosine of the two answers' embeddings
    tool_agree           boolean,                  -- same tool + arguments (NULL: no tools)
    primary_json_valid   boolean,                  -- NULL unless JSON output was requested
    candidate_json_valid boolean,
    judge_verdict        text check (judge_verdict in ('candidate', 'primary', 'tie')),
    judge_reason         text,
    error                text,                     -- the candidate call failed
    created_at           timestamptz not null default now(),
    constraint shadow_results_once unique (config_id, request_id)
);
create index shadow_results_config_idx on shadow_results (config_id, created_at desc);
