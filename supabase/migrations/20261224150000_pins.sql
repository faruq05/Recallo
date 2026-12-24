-- Text a user pinned from a saved chat. Only the backend reads and writes it.
create table public.pins (
  pin_id          uuid primary key default gen_random_uuid(),
  user_id         uuid not null references public.users (user_id) on delete cascade,
  conversation_id uuid not null references public.conversations (conversation_id) on delete cascade,
  message_id      uuid not null references public.chat_logs (message_id) on delete cascade,
  role            text not null check (role in ('user', 'ai')),
  text            text not null check (char_length(text) between 1 and 2000),
  created_at      timestamptz not null default now()
);
create index on public.pins (user_id, created_at desc);

alter table public.pins enable row level security;
revoke all on public.pins from anon, authenticated;
grant all on public.pins to service_role;
