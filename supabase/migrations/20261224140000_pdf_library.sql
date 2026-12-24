-- PDF Library: keep a copy of each uploaded PDF so it can be opened again.
--
-- The bucket is private and has no access policies, so only the backend can reach it.
-- It gives the owner a short-lived link when they open a file.

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('pdfs', 'pdfs', false, 5242880, array['application/pdf'])
on conflict (id) do nothing;

-- Size in bytes of the stored copy. Empty for files uploaded before the library.
alter table public.files add column size integer;
