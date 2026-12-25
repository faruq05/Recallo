-- Each upload is also kept as Markdown, so the bucket must accept that type as well as PDFs.
update storage.buckets
set allowed_mime_types = array['application/pdf', 'text/markdown']
where id = 'pdfs';
