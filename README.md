# Recallo

An AI study companion. Upload a PDF, get topics with summaries, take timed exams, review your
mistakes with flashcards, and come back when spaced repetition says it is time. Turn a PDF or a
request into an interactive mind map to study from, and
see your to-dos on a calendar. You can also chat with an AI tutor or ask
questions about your own documents. Each topic also recommends YouTube videos for the concepts it teaches, and
every PDF you upload is kept in a library where you can open, rename or delete it. You can
pin parts of a chat and jump back to them.

## How it is built

| Part | Technology |
| --- | --- |
| Website (`frontend/`) | React, Vite, Bootstrap |
| API (`backend/`) | Python, Flask |
| Database, sign-in, vector search (`supabase/`) | Supabase (PostgreSQL with pgvector) |
| AI text | Groq, with Google Gemini and OpenRouter (optional) as backups |
| Embeddings | Google Gemini |

The browser reads its own topics and to-dos straight from Supabase, protected by row level
security. Everything that affects scores, exams or review dates goes through the API, which checks
the login token on every request.

## Run it on Windows

You need [Python 3.12](https://www.python.org/downloads/), [Node.js 22](https://nodejs.org/), a free
[Supabase](https://supabase.com) project, a [Groq key](https://console.groq.com/keys) and a
[Gemini key](https://aistudio.google.com/apikey).

### 1. Database

In your Supabase project open **SQL Editor**, paste the whole of each file
in `supabase/migrations/`, oldest first, and press **Run**. Run each file once. When you update an
existing project, run only the files you have not run before.

### 2. API (first PowerShell window)

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
notepad .env          # fill in the four required values
.venv\Scripts\python app.py
```

`SUPABASE_URL` and the `service_role` key are under **Project Settings > API**. Keep the service
role key private: it bypasses all access rules.

### 3. Website (second PowerShell window)

```powershell
cd frontend
npm ci
copy .env.example .env
notepad .env          # Supabase URL and the public "anon" key
npm run dev
```

Open <http://localhost:5173>.

## Research Workspace

The **Research** button in the sidebar opens containers of research papers (PDF, up to 10 MB each) with
six reports: paper analysis, literature matrix, research gaps, topic ideas, paper comparison and
methodology. Reports are saved, editable and export to PDF (through the browser's print window),
Word, and for the matrix, CSV and Excel.

Groq's free plan only allows a few thousand words a minute, so a paper is read in small steps the
first time it is used, and reports show their progress. Reading keeps working from where it stopped.

## Admin panel

The admin panel lives at `/admin` on the same website, with a link at the bottom of the Developers page.
It has its own login, separate from student accounts.

1. Run the migration `supabase/migrations/20261224180000_admin.sql`.
2. Put two long random texts in `backend/.env` as `ADMIN_SETUP_CODE` and `ADMIN_ENCRYPTION_KEY`, and
   restart the API. (`python -c "import secrets; print(secrets.token_urlsafe(32))"` makes one.)
3. Open `/admin`, enter the setup code and create the Master Admin. This works only once.

The Master Admin adds other admins, with the role Admin (chosen permissions) or Viewer (read only).
Providers, API keys, models, fallback order and limits are changed in the panel and apply to the next
request, without a redeploy. The keys and model names in `backend/.env` are only the starting values.
Keys added in the panel are encrypted with `ADMIN_ENCRYPTION_KEY`; if that changes, add them again.
Every request to a provider is recorded in `ai_requests` without its text, and every admin change in
`admin_activity`, which cannot be edited.

## Tests

The tests use a real local database, so they need [Docker Desktop](https://www.docker.com/) and the
[Supabase CLI](https://supabase.com/docs/guides/local-development). AI calls go to a built-in fake,
so no keys or quota are used.

```powershell
supabase start
supabase status        # copy the API URL, anon key and service_role key
$env:TEST_SUPABASE_URL="http://127.0.0.1:54321"
$env:TEST_SUPABASE_ANON_KEY="<anon key>"
$env:TEST_SUPABASE_SERVICE_KEY="<service_role key>"
cd backend
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests
```

For the website run `npm run lint` and `npm run build` in `frontend/`. GitHub runs all of this on
every pull request.

## Deploy for free

`render.yaml` describes both services. In the [Render dashboard](https://dashboard.render.com)
choose **New > Blueprint**, pick this repository and fill in the values it asks for. Then:

1. In Supabase, **Authentication > URL Configuration**, set the Site URL to your website address and
   add `<website address>/signin` to the redirect URLs.
2. For Google or GitHub sign-in, enable the provider in Supabase.
3. For emails, add a [Brevo](https://www.brevo.com) API key and verified sender to the API service.
4. For video recommendations under each topic, create a free
   [YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com) key
   and set `YOUTUBE_API_KEY` on the API service (100 concept searches a day, up to 12 per PDF;
   results are saved). Without it, each concept links to a YouTube search.
5. For daily reminders, add the repository variable `RECALLO_API_URL` and the secret
   `RECALLO_CRON_SECRET` (the `CRON_SECRET` value from Render) on GitHub.

### Free plan limits to know about

- Render's free API sleeps after 15 idle minutes, so the first request can take about a minute.
- A free Supabase project pauses after a week without activity.
- Each kind of task goes to the free model that suits it, and moves to the next when one is limited
  or unavailable. The order is in `ROUTES` in `backend/recallo/services/ai.py`. Chat starts with
  `openai/gpt-oss-120b`, small jobs such as chat titles with `openai/gpt-oss-20b`. The backups are
  Groq's `qwen/qwen3.8-27b`, Gemini's Flash-Lite models, and OpenRouter if `OPENROUTER_API_KEY` is
  set. Document search embeddings have no backup, because another model's vectors would not match
  the stored ones.
- Groq and Gemini have daily limits shared by all users. Recallo also limits each user per day.

## Security

Never commit `.env` files. Keys that were ever committed to this repository are still in its Git
history and must be revoked, not only deleted.
