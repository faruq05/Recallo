-- Research Workspace: containers of research papers and the reports made from them.
--
-- Only the backend reads and writes these tables. Row level security is on with no
-- policies, so the browser can reach nothing here directly.

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('research', 'research', false, 10485760, array['application/pdf'])
on conflict (id) do nothing;

create table public.research_containers (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null references public.users (user_id) on delete cascade,
  name        text not null check (char_length(name) between 1 and 120),
  subject     text not null check (char_length(subject) between 1 and 200),
  description text not null check (char_length(description) between 1 and 2000),
  field       text not null default '',
  keywords    text not null default '',
  icon        text not null default 'flask',
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  unique (id, user_id)
);
create index on public.research_containers (user_id, updated_at desc);

create table public.research_papers (
  id           uuid primary key default gen_random_uuid(),
  container_id uuid not null,
  user_id      uuid not null,
  filename     text not null,
  title        text not null,
  authors      text not null default '',
  year         integer,
  page_count   integer not null default 0,
  size         integer not null default 0,
  hash         text not null,
  status       text not null default 'ready' check (status in ('ready', 'failed')),
  error        text,
  -- What the AI extracted, per chunk of pages. Made once and reused by every report.
  notes        jsonb not null default '{}',
  created_at   timestamptz not null default now(),
  unique (container_id, hash),
  foreign key (container_id, user_id) references public.research_containers (id, user_id) on delete cascade
);
create index on public.research_papers (user_id);

create table public.research_pages (
  paper_id    uuid not null references public.research_papers (id) on delete cascade,
  page_number integer not null,
  content     text not null,
  primary key (paper_id, page_number)
);

create table public.research_reports (
  id           uuid primary key default gen_random_uuid(),
  container_id uuid not null,
  user_id      uuid not null,
  kind         text not null check (kind in ('analysis', 'matrix', 'gaps', 'topics', 'comparison', 'methodology')),
  title        text not null,
  status       text not null default 'generating' check (status in ('generating', 'ready')),
  -- The papers used, kept as they were even if one is removed later.
  sources      jsonb not null default '[]',
  options      jsonb not null default '{}',
  steps        jsonb not null default '[]',
  done_steps   integer not null default 0,
  content      jsonb not null default '{}',
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now(),
  foreign key (container_id, user_id) references public.research_containers (id, user_id) on delete cascade
);
create index on public.research_reports (container_id, created_at desc);

create table public.research_saved_topics (
  id           uuid primary key default gen_random_uuid(),
  container_id uuid not null,
  user_id      uuid not null,
  title        text not null,
  data         jsonb not null,
  created_at   timestamptz not null default now(),
  unique (container_id, title),
  foreign key (container_id, user_id) references public.research_containers (id, user_id) on delete cascade
);

do $$
declare t text;
begin
  foreach t in array array['research_containers', 'research_papers', 'research_pages',
                           'research_reports', 'research_saved_topics'] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on public.%I from anon, authenticated', t);
    execute format('grant all on public.%I to service_role', t);
  end loop;
end $$;
