-- Adaptive AI Agent: initial schema (PRD §11).
-- The browser never talks to Supabase directly; the server uses the service-role key.
-- RLS is enabled with no policies, so anon/authenticated keys cannot read anything.

create extension if not exists pgcrypto;

-- 11.1 conversations ---------------------------------------------------------
create table public.conversations (
  id uuid primary key default gen_random_uuid(),
  title text not null default 'Conversation',
  status text not null default 'active' check (status in ('active', 'human_takeover')),
  summary text,
  summarized_until timestamptz,
  -- Single visible conversation: the app always loads the primary one.
  is_primary boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create unique index conversations_single_primary on public.conversations (is_primary) where is_primary;

-- 11.2 messages --------------------------------------------------------------
create table public.messages (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations (id) on delete cascade,
  role text not null check (role in ('user', 'assistant', 'system', 'tool')),
  content text not null default '',
  metadata jsonb not null default '{}'::jsonb,
  -- Client-generated id; makes message submission idempotent.
  client_message_id text,
  created_at timestamptz not null default now()
);
create index messages_conversation_created on public.messages (conversation_id, created_at);
create unique index messages_client_id on public.messages (conversation_id, client_message_id) where client_message_id is not null;

-- 11.3 sentiment_events --------------------------------------------------------
create table public.sentiment_events (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations (id) on delete cascade,
  message_id uuid references public.messages (id) on delete cascade,
  sentiment text not null check (sentiment in ('positive', 'negative', 'neutral')),
  frustration_score numeric(5, 1) not null,
  urgency_score numeric(5, 1) not null,
  confidence numeric(5, 4) not null,
  escalation_intent boolean not null default false,
  human_requested boolean not null default false,
  details jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index sentiment_events_conversation_created on public.sentiment_events (conversation_id, created_at);

-- 11.4 behaviour_events --------------------------------------------------------
create table public.behaviour_events (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations (id) on delete cascade,
  previous_mode text not null,
  new_mode text not null,
  reason text not null,
  policy jsonb not null,
  created_at timestamptz not null default now()
);
create index behaviour_events_conversation_created on public.behaviour_events (conversation_id, created_at);

-- 11.5 tool_executions -----------------------------------------------------------
create table public.tool_executions (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations (id) on delete cascade,
  message_id uuid references public.messages (id) on delete set null,
  tool_name text not null,
  input jsonb not null default '{}'::jsonb,
  output jsonb,
  status text not null,
  execution_duration_ms integer,
  error text,
  created_at timestamptz not null default now()
);
create index tool_executions_conversation_created on public.tool_executions (conversation_id, created_at);

-- 11.6 conversation_state -------------------------------------------------------
create table public.conversation_state (
  conversation_id uuid primary key references public.conversations (id) on delete cascade,
  frustration_score numeric(5, 1) not null default 0,
  urgency_score numeric(5, 1) not null default 0,
  current_mode text not null default 'normal',
  messages_in_mode integer not null default 0,
  unresolved_issues jsonb not null default '[]'::jsonb,
  previously_provided_info jsonb not null default '{}'::jsonb,
  failed_actions jsonb not null default '[]'::jsonb,
  pending_actions jsonb not null default '[]'::jsonb,
  current_task text,
  human_takeover boolean not null default false,
  handover_summary text,
  updated_at timestamptz not null default now()
);

-- 11.7 agent_settings -------------------------------------------------------------
create table public.agent_settings (
  id uuid primary key default gen_random_uuid(),
  llm_provider text not null default 'gemini',
  llm_model text not null,
  memory_model text not null,
  thinking_level text not null default 'low',
  sentiment_model text not null,
  behaviour_thresholds jsonb not null,
  tool_configuration jsonb not null,
  model_pricing jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);

-- Execution timeline, so the dashboard survives reloads and restarts (PRD §12).
create table public.agent_events (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations (id) on delete cascade,
  type text not null,
  label text,
  level text not null default 'info',
  data jsonb not null default '{}'::jsonb,
  duration_ms integer,
  created_at timestamptz not null default now()
);
create index agent_events_conversation_created on public.agent_events (conversation_id, created_at);

-- updated_at maintenance -----------------------------------------------------------
create or replace function public.touch_updated_at() returns trigger language plpgsql as $$
begin
  new.updated_at = now();
  return new;
end $$;

create trigger conversations_touch before update on public.conversations
  for each row execute function public.touch_updated_at();
create trigger conversation_state_touch before update on public.conversation_state
  for each row execute function public.touch_updated_at();
create trigger agent_settings_touch before update on public.agent_settings
  for each row execute function public.touch_updated_at();

alter table public.conversations enable row level security;
alter table public.messages enable row level security;
alter table public.sentiment_events enable row level security;
alter table public.behaviour_events enable row level security;
alter table public.tool_executions enable row level security;
alter table public.conversation_state enable row level security;
alter table public.agent_settings enable row level security;
alter table public.agent_events enable row level security;
