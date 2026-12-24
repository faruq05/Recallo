-- Mind maps: AI-made study plans the user can open again and tick off.
--
-- Run this after the initial schema. The backend writes each map. The browser may
-- read its own maps, rename them, tick off steps and delete them.

create table public.mind_maps (
  map_id     uuid primary key default gen_random_uuid(),
  user_id    uuid not null references public.users (user_id) on delete cascade,
  title      text not null check (char_length(title) between 1 and 200),
  prompt     text not null default '',
  file_name  text,
  branches   jsonb not null,
  step_count smallint not null check (step_count > 0),
  -- IDs of the finished steps. Only nodes without children count as steps.
  done_steps smallint[] not null default '{}' check (cardinality(done_steps) <= 200),
  created_at timestamptz not null default now()
);
create index on public.mind_maps (user_id, created_at desc);

alter table public.mind_maps enable row level security;
revoke all on public.mind_maps from anon, authenticated;
grant all on public.mind_maps to service_role;
grant select, delete on public.mind_maps to authenticated;
grant update (title, done_steps) on public.mind_maps to authenticated;

create policy own_maps_read on public.mind_maps for select to authenticated
  using (user_id = (select auth.uid()));
create policy own_maps_edit on public.mind_maps for update to authenticated
  using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
create policy own_maps_delete on public.mind_maps for delete to authenticated
  using (user_id = (select auth.uid()));
