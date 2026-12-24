-- The admin panel: who may use it, which AI providers and models Recallo asks, what they
-- cost, what each student may use, and a log of every change. Nothing here is readable from
-- a browser: only the backend's service role can touch it.

create table public.admin_members (
  user_id              uuid primary key references auth.users (id) on delete cascade,
  name                 text not null,
  email                text not null,
  role                 text not null check (role in ('master', 'admin', 'viewer')),
  permissions          text[] not null default '{}',
  active               boolean not null default true,
  -- Set when someone else chose the password.
  must_change_password boolean not null default false,
  last_seen_at         timestamptz,
  created_at           timestamptz not null default now()
);
-- There is one Master Admin, and a second one cannot appear even if two people race to set up.
create unique index one_master_admin on public.admin_members (role) where role = 'master';

create table public.ai_providers (
  id                  uuid primary key default gen_random_uuid(),
  slug                text not null unique,
  name                text not null,
  kind                text not null check (kind in ('openai', 'gemini')),
  -- Empty for the built-in providers, whose address comes from the server's settings.
  base_url            text,
  enabled             boolean not null default true,
  priority            integer not null default 100,
  -- Whether the key in the server's environment may be used.
  use_env_key         boolean not null default true,
  requests_per_minute integer check (requests_per_minute > 0),
  requests_per_day    integer check (requests_per_day > 0),
  tokens_per_day      bigint check (tokens_per_day > 0),
  last_check          jsonb,
  created_at          timestamptz not null default now()
);

create table public.ai_keys (
  id          uuid primary key default gen_random_uuid(),
  provider_id uuid not null references public.ai_providers (id) on delete cascade,
  name        text not null,
  secret      text not null,  -- encrypted by the backend
  hint        text not null,
  enabled     boolean not null default true,
  created_at  timestamptz not null default now(),
  replaced_at timestamptz
);
create index on public.ai_keys (provider_id);

create table public.ai_models (
  id           uuid primary key default gen_random_uuid(),
  provider_id  uuid not null references public.ai_providers (id) on delete cascade,
  name         text not null,
  enabled      boolean not null default true,
  paid         boolean not null default false,
  -- US dollars per million tokens
  input_price  numeric(12, 4) not null default 0 check (input_price >= 0),
  output_price numeric(12, 4) not null default 0 check (output_price >= 0),
  -- What the provider last said about its own limits
  quota        jsonb,
  created_at   timestamptz not null default now(),
  unique (provider_id, name)
);

-- The models a feature tries, best first.
create table public.ai_routes (
  feature   text primary key,
  model_ids uuid[] not null default '{}'
);

create table public.app_settings (
  id                 smallint primary key default 1 check (id = 1),
  auto_fallback      boolean not null default true,
  paid_models        text not null default 'off' check (paid_models in ('off', 'premium', 'all')),
  daily_spend_cap    numeric(12, 2) check (daily_spend_cap >= 0),
  monthly_spend_cap  numeric(12, 2) check (monthly_spend_cap >= 0),
  warn_at            integer not null default 80 check (warn_at between 1 and 100),
  ai_paused          boolean not null default false,
  disabled_features  text[] not null default '{}',
  -- AI actions. An empty daily limit means the one in the server's settings.
  free_daily         integer check (free_daily >= 0),
  free_monthly       integer check (free_monthly >= 0),
  premium_daily      integer check (premium_daily >= 0) default 300,
  premium_monthly    integer check (premium_monthly >= 0),
  anonymous_daily    integer check (anonymous_daily >= 0),
  total_daily        integer check (total_daily >= 0)
);
insert into public.app_settings (id) values (1);

create table public.student_accounts (
  user_id           uuid primary key references public.users (user_id) on delete cascade,
  plan              text not null default 'free' check (plan in ('free', 'premium')),
  -- Empty means the plan's limit.
  daily_limit       integer check (daily_limit >= 0),
  monthly_limit     integer check (monthly_limit >= 0),
  disabled_features text[] not null default '{}',
  suspended         boolean not null default false,
  updated_at        timestamptz not null default now()
);

-- One row for every request sent to a provider, including the failed ones. No prompts or answers.
create table public.ai_requests (
  id            bigint generated always as identity primary key,
  created_at    timestamptz not null default now(),
  user_id       uuid,
  feature       text not null,
  provider      text not null,
  model         text not null,
  status        text not null check (status in ('ok', 'limited', 'rejected', 'error')),
  http_status   integer,
  input_tokens  integer not null default 0,
  output_tokens integer not null default 0,
  cost          numeric(14, 8) not null default 0,
  latency_ms    integer not null default 0,
  error         text
);
create index on public.ai_requests (created_at desc);
create index on public.ai_requests (user_id, created_at desc);
create index on public.ai_requests (provider, created_at desc);

create table public.admin_activity (
  id          bigint generated always as identity primary key,
  created_at  timestamptz not null default now(),
  actor_id    uuid,
  actor_name  text not null,
  actor_email text not null,
  area        text not null,
  action      text not null,
  target      text not null default '',
  ok          boolean not null default true
);
create index on public.admin_activity (created_at desc);

-- Access -------------------------------------------------------------------------

do $$
declare t text;
begin
  foreach t in array array['admin_members', 'ai_providers', 'ai_keys', 'ai_models', 'ai_routes',
                           'app_settings', 'student_accounts', 'ai_requests', 'admin_activity'] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on public.%I from anon, authenticated', t);
    execute format('grant all on public.%I to service_role', t);
  end loop;
end $$;
-- The log can be added to, but not rewritten.
revoke update, delete, truncate on public.admin_activity from service_role;

-- What the backend asks ------------------------------------------------------------

-- Everything needed to choose a model, in one round trip.
create function public.ai_catalog() returns jsonb
language sql stable set search_path = public as $$
  select jsonb_build_object(
    'providers', (select coalesce(jsonb_agg(to_jsonb(p) order by p.priority, p.created_at, p.slug), '[]') from ai_providers p),
    'keys', (select coalesce(jsonb_agg(to_jsonb(k) order by k.created_at, k.id), '[]') from ai_keys k),
    'models', (select coalesce(jsonb_agg(to_jsonb(m) order by m.created_at, m.name), '[]') from ai_models m),
    'routes', (select coalesce(jsonb_object_agg(r.feature, r.model_ids), '{}') from ai_routes r),
    'settings', (select to_jsonb(s) from app_settings s));
$$;

-- What each provider has done in the last minute, today and this month (UTC).
create function public.ai_load() returns table (
  provider text, minute_requests bigint, day_requests bigint, day_tokens bigint, day_cost numeric,
  month_requests bigint, month_tokens bigint, month_cost numeric)
language sql stable set search_path = public as $$
  select r.provider,
    count(*) filter (where r.created_at > now() - interval '1 minute'),
    count(*) filter (where r.created_at >= date_trunc('day', now())),
    coalesce(sum(r.input_tokens + r.output_tokens) filter (where r.created_at >= date_trunc('day', now())), 0),
    coalesce(sum(r.cost) filter (where r.created_at >= date_trunc('day', now())), 0),
    count(*),
    coalesce(sum(r.input_tokens + r.output_tokens), 0),
    coalesce(sum(r.cost), 0)
  from ai_requests r
  where r.created_at >= least(date_trunc('month', now()), now() - interval '1 minute')
  group by r.provider;
$$;

create function public.record_ai_request(p_row jsonb, p_model_id uuid default null, p_quota jsonb default null)
returns void language plpgsql set search_path = public as $$
begin
  insert into ai_requests (user_id, feature, provider, model, status, http_status, input_tokens,
                           output_tokens, cost, latency_ms, error)
  select x.user_id, x.feature, x.provider, x.model, x.status, x.http_status, coalesce(x.input_tokens, 0),
         coalesce(x.output_tokens, 0), coalesce(x.cost, 0), coalesce(x.latency_ms, 0), x.error
    from jsonb_to_record(p_row) as x(user_id uuid, feature text, provider text, model text, status text,
      http_status integer, input_tokens integer, output_tokens integer, cost numeric, latency_ms integer, error text);
  if p_quota is not null then
    update ai_models set quota = p_quota where id = p_model_id;
  end if;
end $$;

-- Take from an allowance. Says which limit was reached, or 'ok'.
create function public.use_ai_allowance(p_subject text, p_cost integer, p_daily integer, p_monthly integer)
returns text language plpgsql set search_path = public as $$
declare v_month bigint; v_count integer;
begin
  insert into ai_usage (subject, day, count) values (p_subject, current_date, 0) on conflict do nothing;
  -- Locking today's row keeps two requests from passing the monthly check together.
  perform 1 from ai_usage where subject = p_subject and day = current_date for update;
  if p_monthly is not null then
    select sum(count) into v_month from ai_usage
     where subject = p_subject and day >= date_trunc('month', current_date)::date;
    if v_month + p_cost > p_monthly then return 'month'; end if;
  end if;
  update ai_usage set count = count + p_cost
   where subject = p_subject and day = current_date and count + p_cost <= p_daily
  returning count into v_count;
  return case when v_count is null then 'day' else 'ok' end;
end $$;

-- Reports --------------------------------------------------------------------------

create function public.admin_usage_days(p_days integer, p_user uuid default null) returns table (
  day date, requests bigint, failed bigint, input_tokens bigint, output_tokens bigint, cost numeric)
language sql stable set search_path = public as $$
  select d::date, count(r.id), count(r.id) filter (where r.status <> 'ok'),
         coalesce(sum(r.input_tokens), 0), coalesce(sum(r.output_tokens), 0), coalesce(sum(r.cost), 0)
    from generate_series(current_date - (p_days - 1), current_date, interval '1 day') d
    left join ai_requests r on r.created_at >= d and r.created_at < d + interval '1 day'
         and (p_user is null or r.user_id = p_user)
   group by d order by d;
$$;

create function public.admin_usage_split(p_since timestamptz, p_user uuid default null) returns table (
  provider text, model text, feature text, requests bigint, failed bigint, input_tokens bigint,
  output_tokens bigint, cost numeric, latency_ms bigint)
language sql stable set search_path = public as $$
  select r.provider, r.model, r.feature, count(*), count(*) filter (where r.status <> 'ok'),
         sum(r.input_tokens), sum(r.output_tokens), sum(r.cost),
         coalesce(avg(r.latency_ms) filter (where r.status = 'ok'), 0)::bigint
    from ai_requests r
   where r.created_at >= p_since and (p_user is null or r.user_id = p_user)
   group by r.provider, r.model, r.feature order by count(*) desc;
$$;

-- The last answer and the last failure of each provider.
create function public.admin_provider_health() returns table (
  provider text, last_ok timestamptz, last_failure timestamptz, failure_status text, failure_error text, latency_ms bigint)
language sql stable set search_path = public as $$
  select p.slug, ok.created_at, bad.created_at, bad.status, bad.error, ok.latency_ms::bigint
    from ai_providers p
    left join lateral (select r.created_at, r.latency_ms from ai_requests r
                        where r.provider = p.slug and r.status = 'ok' order by r.created_at desc limit 1) ok on true
    left join lateral (select r.created_at, r.status, r.error from ai_requests r
                        where r.provider = p.slug and r.status <> 'ok' order by r.created_at desc limit 1) bad on true;
$$;

create function public.admin_student_counts() returns table (
  total bigint, active bigint, premium bigint, suspended bigint, new_this_month bigint)
language sql stable security definer set search_path = '' as $$
  select count(*),
    count(*) filter (where a.last_sign_in_at > now() - interval '7 days' or exists (
      select 1 from public.ai_requests r where r.user_id = u.user_id and r.created_at > now() - interval '7 days')),
    count(*) filter (where s.plan = 'premium'),
    count(*) filter (where s.suspended),
    count(*) filter (where u.created_at >= date_trunc('month', now()))
  from public.users u
  join auth.users a on a.id = u.user_id
  left join public.student_accounts s on s.user_id = u.user_id
  where not exists (select 1 from public.admin_members m where m.user_id = u.user_id);
$$;

create function public.admin_students(
  p_search text default '', p_filter text default '', p_sort text default 'newest',
  p_limit integer default 25, p_offset integer default 0, p_user uuid default null)
returns table (
  user_id uuid, name text, email text, created_at timestamptz, last_sign_in_at timestamptz,
  plan text, daily_limit integer, monthly_limit integer, disabled_features text[], suspended boolean,
  used_today bigint, used_month bigint, requests bigint, tokens bigint, cost numeric, total bigint)
language sql stable security definer set search_path = '' as $$
  select u.user_id, u.name, u.email, u.created_at, a.last_sign_in_at,
    coalesce(s.plan, 'free'), s.daily_limit, s.monthly_limit, coalesce(s.disabled_features, '{}'),
    coalesce(s.suspended, false), coalesce(q.today, 0), coalesce(q.month, 0),
    coalesce(r.requests, 0), coalesce(r.tokens, 0), coalesce(r.cost, 0), count(*) over ()
  from public.users u
  join auth.users a on a.id = u.user_id
  left join public.student_accounts s on s.user_id = u.user_id
  left join lateral (
    select sum(x.count) filter (where x.day = current_date) as today, sum(x.count) as month
      from public.ai_usage x
     where x.subject = 'user:' || u.user_id and x.day >= date_trunc('month', current_date)::date) q on true
  left join lateral (
    select count(*) as requests, sum(x.input_tokens + x.output_tokens) as tokens, sum(x.cost) as cost
      from public.ai_requests x
     where x.user_id = u.user_id and x.created_at > now() - interval '30 days') r on true
  where not exists (select 1 from public.admin_members m where m.user_id = u.user_id)
    and (p_user is null or u.user_id = p_user)
    and (p_search = '' or strpos(lower(coalesce(u.name, '') || ' ' || coalesce(u.email, '')), lower(p_search)) > 0)
    and (p_filter = '' or (p_filter = 'suspended' and coalesce(s.suspended, false))
         or (p_filter in ('free', 'premium') and coalesce(s.plan, 'free') = p_filter))
  order by case when p_sort = 'usage' then coalesce(r.requests, 0) end desc nulls last, u.created_at desc, u.user_id
  limit p_limit offset p_offset;
$$;

-- Sign someone out everywhere, after a suspension or a password reset.
create function public.admin_end_sessions(p_user uuid) returns void
language sql security definer set search_path = '' as $$
  delete from auth.sessions where user_id = p_user;
$$;

do $$
declare f text;
begin
  foreach f in array array[
    'ai_catalog()', 'ai_load()', 'record_ai_request(jsonb, uuid, jsonb)',
    'use_ai_allowance(text, integer, integer, integer)', 'admin_usage_days(integer, uuid)',
    'admin_usage_split(timestamptz, uuid)', 'admin_provider_health()', 'admin_student_counts()',
    'admin_students(text, text, text, integer, integer, uuid)', 'admin_end_sessions(uuid)'] loop
    execute format('revoke execute on function public.%s from public, anon, authenticated', f);
    execute format('grant execute on function public.%s to service_role', f);
  end loop;
end $$;
