-- 006: the reference refund agent's own (mock) orders database, in its own schema.
-- This is application data of a *client* of the platform, not platform data.

create schema if not exists refund_agent;

create table refund_agent.customers (
    id          text primary key,
    name        text not null,
    phone       text not null unique,   -- 10 digits, no prefix
    email       text not null unique,
    created_at  timestamptz not null default now()
);

create table refund_agent.orders (
    id            text primary key,     -- e.g. TMT-4521
    customer_id   text not null references refund_agent.customers (id) on delete cascade,
    restaurant    text not null,
    status        text not null check (status in ('delivered', 'on_the_way', 'cancelled')),
    total_inr     numeric(10, 2) not null,
    placed_at     timestamptz not null,
    promised_at   timestamptz not null,
    delivered_at  timestamptz
);
create index on refund_agent.orders (customer_id, placed_at desc);

create table refund_agent.order_items (
    order_id   text not null references refund_agent.orders (id) on delete cascade,
    name       text not null,
    qty        integer not null default 1,
    price_inr  numeric(10, 2) not null
);

create table refund_agent.refunds (
    id               uuid primary key default gen_random_uuid(),
    order_id         text not null unique references refund_agent.orders (id) on delete cascade,
    customer_id      text not null references refund_agent.customers (id) on delete cascade,
    amount_inr       numeric(10, 2) not null check (amount_inr > 0),
    reason           text not null,
    conversation_id  text,
    created_at       timestamptz not null default now()
);

create table refund_agent.escalations (
    id               uuid primary key default gen_random_uuid(),
    order_id         text references refund_agent.orders (id) on delete cascade,
    customer_id      text references refund_agent.customers (id) on delete cascade,
    summary          text not null,
    conversation_id  text,
    status           text not null default 'open',
    created_at       timestamptz not null default now()
);

create table refund_agent.conversations (
    id          text primary key,
    messages    jsonb not null default '[]',  -- user / assistant / tool turns (no system prompt)
    events      jsonb not null default '[]',  -- per-step: model, tool calls, latency, cost, request id
    created_at  timestamptz not null default now(),
    updated_at  timestamptz not null default now()
);
