-- Recallo database schema.
--
-- Rule of thumb: the browser may read its own rows and manage its own to-dos and
-- topic labels. Everything that affects scores, exams or review dates is written
-- only by the backend, which uses the service role and bypasses these policies.

create extension if not exists vector with schema extensions;

-- People -----------------------------------------------------------------------

create table public.users (
  user_id    uuid primary key references auth.users (id) on delete cascade,
  name       text,
  email      text,
  created_at timestamptz not null default now()
);

create table public.user_settings (
  user_id         uuid primary key references public.users (user_id) on delete cascade,
  email_results   boolean not null default true,
  daily_reminders boolean not null default true,
  updated_at      timestamptz not null default now()
);

create function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.users (user_id, name, email)
  values (
    new.id,
    coalesce(new.raw_user_meta_data ->> 'full_name', new.raw_user_meta_data ->> 'name'),
    new.email
  )
  on conflict (user_id) do nothing;
  return new;
end $$;

create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- Uploaded files ---------------------------------------------------------------

-- kind 'chat' is used by document chat, kind 'study' by topic generation.
create table public.files (
  id         uuid primary key default gen_random_uuid(),
  user_id    uuid not null references public.users (user_id) on delete cascade,
  name       text not null,
  hash       text not null,
  kind       text not null check (kind in ('chat', 'study')),
  created_at timestamptz not null default now(),
  unique (user_id, kind, hash)
);

create table public.document_chunks (
  id          bigint generated always as identity primary key,
  file_id     uuid not null references public.files (id) on delete cascade,
  user_id     uuid not null references public.users (user_id) on delete cascade,
  chunk_index integer not null,
  content     text not null,
  embedding   extensions.vector(768) not null
);
create index on public.document_chunks (user_id);
create index on public.document_chunks (file_id, chunk_index);

create function public.match_document_chunks(
  p_user_id uuid, p_embedding extensions.vector(768), p_count integer default 5
) returns table (content text, file_name text, similarity double precision)
language sql stable set search_path = public, extensions as $$
  select c.content, f.name, 1 - (c.embedding <=> p_embedding)
  from public.document_chunks c
  join public.files f on f.id = c.file_id
  where c.user_id = p_user_id
  order by c.embedding <=> p_embedding
  limit least(greatest(p_count, 1), 20)
$$;

-- Topics and reviews -----------------------------------------------------------

create table public.topics (
  topic_id       uuid primary key default gen_random_uuid(),
  user_id        uuid not null references public.users (user_id) on delete cascade,
  file_id        uuid not null references public.files (id) on delete cascade,
  file_name      text not null,
  title          text not null check (char_length(title) between 1 and 200),
  topic_summary  text,
  merged_content text not null,
  topic_status   text not null default 'Ongoing' check (topic_status in ('Ongoing', 'Completed', 'Weak')),
  archive_status text not null default 'not_archived' check (archive_status in ('not_archived', 'archived')),
  created_at     timestamptz not null default now()
);
create index on public.topics (user_id, archive_status);
create index on public.topics (file_id);

create table public.user_topic_review_features (
  user_id          uuid not null references public.users (user_id) on delete cascade,
  topic_id         uuid not null references public.topics (topic_id) on delete cascade,
  latest_score     double precision not null,
  avg_score        double precision not null,
  attempts_count   integer not null,
  repetitions      integer not null default 0,
  ease             double precision not null default 2.5,
  interval_days    integer not null default 1,
  last_attempt     timestamptz not null default now(),
  next_review_date date not null,
  mastered         boolean not null default false,
  last_reminded_on date,
  primary key (user_id, topic_id)
);

-- Exams ------------------------------------------------------------------------

create table public.quiz_questions (
  question_id uuid primary key default gen_random_uuid(),
  user_id     uuid not null references public.users (user_id) on delete cascade,
  topic_id    uuid not null references public.topics (topic_id) on delete cascade,
  prompt      text not null,
  options     jsonb not null,
  answer      text not null check (answer in ('A', 'B', 'C', 'D')),
  explanation text not null default '',
  created_at  timestamptz not null default now()
);
create index on public.quiz_questions (topic_id);

-- An exam the user has started. Answers stay on the server until it is submitted.
create table public.exams (
  exam_id      uuid primary key default gen_random_uuid(),
  user_id      uuid not null references public.users (user_id) on delete cascade,
  topic_id     uuid not null references public.topics (topic_id) on delete cascade,
  question_ids uuid[] not null,
  started_at   timestamptz not null default now(),
  expires_at   timestamptz not null,
  submitted_at timestamptz
);
create index on public.exams (user_id, topic_id);

create table public.quiz_attempts (
  attempt_id   uuid primary key default gen_random_uuid(),
  user_id      uuid not null references public.users (user_id) on delete cascade,
  topic_id     uuid not null references public.topics (topic_id) on delete cascade,
  score        double precision not null check (score between 0 and 10),
  submitted_at timestamptz not null default now()
);
create index on public.quiz_attempts (user_id, topic_id, submitted_at);

create table public.quiz_answers (
  answer_id            uuid primary key default gen_random_uuid(),
  attempt_id           uuid not null references public.quiz_attempts (attempt_id) on delete cascade,
  question_id          uuid not null references public.quiz_questions (question_id) on delete cascade,
  position             integer not null,
  selected_answer      text check (selected_answer in ('A', 'B', 'C', 'D')),
  selected_answer_text text,
  is_correct           boolean not null
);
create index on public.quiz_answers (attempt_id);

create table public.flashcards (
  id             uuid primary key default gen_random_uuid(),
  user_id        uuid not null references public.users (user_id) on delete cascade,
  attempt_id     uuid not null references public.quiz_attempts (attempt_id) on delete cascade,
  topic_id       uuid not null references public.topics (topic_id) on delete cascade,
  core_concept   text not null,
  key_theory     text not null,
  common_mistake text,
  created_at     timestamptz not null default now()
);
create index on public.flashcards (attempt_id);

-- Saves a finished exam in one transaction. The row lock on the exam means a
-- repeated or concurrent submit cannot create a second attempt.
create function public.submit_exam(
  p_exam_id uuid, p_user_id uuid, p_score double precision, p_answers jsonb,
  p_review jsonb, p_status text
) returns uuid
language plpgsql set search_path = public as $$
declare
  v_exam    public.exams;
  v_attempt uuid;
begin
  select * into v_exam from public.exams
   where exam_id = p_exam_id and user_id = p_user_id for update;
  if not found then
    raise exception 'exam_not_found';
  end if;
  if v_exam.submitted_at is not null then
    raise exception 'exam_already_submitted';
  end if;

  insert into public.quiz_attempts (user_id, topic_id, score)
  values (p_user_id, v_exam.topic_id, p_score)
  returning attempt_id into v_attempt;

  insert into public.quiz_answers
    (attempt_id, question_id, position, selected_answer, selected_answer_text, is_correct)
  select v_attempt, a.question_id, a.position, a.selected_answer, a.selected_answer_text, a.is_correct
    from jsonb_to_recordset(p_answers) as a(
      question_id uuid, position integer, selected_answer text,
      selected_answer_text text, is_correct boolean);

  insert into public.user_topic_review_features
    (user_id, topic_id, latest_score, avg_score, attempts_count, repetitions, ease,
     interval_days, last_attempt, next_review_date, mastered, last_reminded_on)
  values
    (p_user_id, v_exam.topic_id, p_score, (p_review ->> 'avg_score')::double precision,
     (p_review ->> 'attempts_count')::integer, (p_review ->> 'repetitions')::integer,
     (p_review ->> 'ease')::double precision, (p_review ->> 'interval_days')::integer,
     now(), (p_review ->> 'next_review_date')::date, (p_review ->> 'mastered')::boolean, null)
  on conflict (user_id, topic_id) do update set
     latest_score = excluded.latest_score, avg_score = excluded.avg_score,
     attempts_count = excluded.attempts_count, repetitions = excluded.repetitions,
     ease = excluded.ease, interval_days = excluded.interval_days,
     last_attempt = excluded.last_attempt, next_review_date = excluded.next_review_date,
     mastered = excluded.mastered, last_reminded_on = null;

  update public.topics set topic_status = p_status where topic_id = v_exam.topic_id;
  update public.exams set submitted_at = now() where exam_id = p_exam_id;
  return v_attempt;
end $$;

-- Chat -------------------------------------------------------------------------

create table public.conversations (
  conversation_id uuid primary key default gen_random_uuid(),
  user_id         uuid not null references public.users (user_id) on delete cascade,
  title           text not null default 'New Chat',
  created_at      timestamptz not null default now(),
  updated_at      timestamptz not null default now()
);
create index on public.conversations (user_id, updated_at desc);

create table public.chat_logs (
  message_id       uuid primary key default gen_random_uuid(),
  conversation_id  uuid not null references public.conversations (conversation_id) on delete cascade,
  user_id          uuid not null references public.users (user_id) on delete cascade,
  user_message     text not null,
  response_message text not null,
  created_at       timestamptz not null default now()
);
create index on public.chat_logs (conversation_id, created_at);

-- To-do board ------------------------------------------------------------------

create table public.todos (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null default auth.uid() references public.users (user_id) on delete cascade,
  title       text not null check (char_length(title) between 1 and 200),
  description text not null default '',
  status      text not null default 'todo' check (status in ('todo', 'on_hold', 'completed')),
  due_date    timestamptz not null default now(),
  created_at  timestamptz not null default now()
);
create index on public.todos (user_id, created_at);

-- AI usage, for per-user daily limits -------------------------------------------

create table public.ai_usage (
  subject text not null,
  day     date not null default current_date,
  count   integer not null default 0,
  primary key (subject, day)
);

create function public.consume_ai_quota(p_subject text, p_cost integer, p_limit integer)
returns boolean language plpgsql set search_path = public as $$
declare v_count integer;
begin
  insert into public.ai_usage (subject, day, count) values (p_subject, current_date, 0)
  on conflict do nothing;
  update public.ai_usage set count = count + p_cost
   where subject = p_subject and day = current_date and count + p_cost <= p_limit
  returning count into v_count;
  return v_count is not null;
end $$;

-- Access rules -----------------------------------------------------------------

-- Start from nothing, then grant only what the browser needs.
revoke all on all tables in schema public from anon, authenticated;
revoke execute on all functions in schema public from public, anon, authenticated;
grant all on all tables in schema public to service_role;
grant usage, select on all sequences in schema public to service_role;
grant execute on all functions in schema public to service_role;
alter default privileges in schema public revoke all on tables from anon, authenticated;
alter default privileges in schema public revoke execute on functions from public, anon, authenticated;

do $$
declare t text;
begin
  foreach t in array array[
    'users', 'user_settings', 'files', 'document_chunks', 'topics',
    'user_topic_review_features', 'quiz_questions', 'exams', 'quiz_attempts',
    'quiz_answers', 'flashcards', 'conversations', 'chat_logs', 'todos', 'ai_usage'
  ] loop
    execute format('alter table public.%I enable row level security', t);
  end loop;
end $$;

grant select on public.users, public.topics, public.user_topic_review_features,
  public.quiz_attempts to authenticated;
grant update (title, archive_status) on public.topics to authenticated;
grant delete on public.topics to authenticated;
grant select, insert, update, delete on public.todos to authenticated;

create policy own_profile on public.users for select to authenticated
  using (user_id = (select auth.uid()));
create policy own_topics_read on public.topics for select to authenticated
  using (user_id = (select auth.uid()));
create policy own_topics_edit on public.topics for update to authenticated
  using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
create policy own_topics_delete on public.topics for delete to authenticated
  using (user_id = (select auth.uid()));
create policy own_reviews on public.user_topic_review_features for select to authenticated
  using (user_id = (select auth.uid()));
create policy own_attempts on public.quiz_attempts for select to authenticated
  using (user_id = (select auth.uid()));
create policy own_todos on public.todos for all to authenticated
  using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
