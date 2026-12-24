-- Videos found for a topic, saved so that each topic is only searched once.
-- Written by the backend only.
alter table public.topics add column study_materials jsonb;
