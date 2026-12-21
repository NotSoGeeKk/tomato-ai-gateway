-- 002: request traces (written asynchronously by the trace drain, never by the gateway)

create table traces (
    request_id        text primary key,          -- idempotency key: redelivery is a no-op
    ts                timestamptz not null,
    team_id           uuid,                       -- no FK: traces outlive deleted teams
    key_id            uuid,
    endpoint          text not null,
    requested_model   text,
    routing_policy    text,
    model             text,                       -- model that served the request
    provider          text,
    stream            boolean not null default false,
    status            text not null check (status in ('ok', 'error', 'stream_error')),
    http_status       integer not null,
    error_type        text,
    error_message     text,
    fallback_count    integer not null default 0,
    attempts          jsonb not null default '[]', -- failed hops before the serving model
    chaos             text[] not null default '{}',
    cache_hit         boolean not null default false,
    prompt_tokens     integer,
    completion_tokens integer,
    total_tokens      integer,
    usage_estimated   boolean not null default false,
    cost_inr          numeric(14, 6) not null default 0,
    latency_ms        real,                       -- request start -> last byte
    ttft_ms           real,                       -- request start -> first byte to client
    provider_ms       real,                       -- time spent waiting on providers
    overhead_ms       real,                       -- latency_ms - provider_ms
    session_id        text,                       -- X-Tomato-Session: groups agent runs
    metadata          jsonb not null default '{}'
);

create index traces_ts_idx on traces (ts desc);
create index traces_team_ts_idx on traces (team_id, ts desc);
create index traces_session_idx on traces (session_id, ts) where session_id is not null;
