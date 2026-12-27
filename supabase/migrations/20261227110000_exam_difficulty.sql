-- The difficulty a question was written at, so an exam only repeats mistakes of the same difficulty.
-- Questions written before this have none and count as medium.
alter table public.quiz_questions
  add column difficulty text check (difficulty in ('easy', 'medium', 'hard'));
