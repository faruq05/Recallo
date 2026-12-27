-- What a student tells Recallo about themselves (Customise Recall). Only the backend reads and writes it.
create table public.personalisation (
  user_id    uuid primary key references public.users (user_id) on delete cascade,
  enabled    boolean not null default true,
  profile    jsonb not null default '{}'::jsonb check (jsonb_typeof(profile) = 'object'),
  updated_at timestamptz not null default now()
);

alter table public.personalisation enable row level security;
revoke all on public.personalisation from anon, authenticated;
grant all on public.personalisation to service_role;
