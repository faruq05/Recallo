# Recallo

**An AI study companion.** Upload a PDF, get its topics with summaries, take timed exams, learn
from your mistakes, and come back when spaced repetition says it is time.

- [About](#about)
- [Features](#features)
- [How it is built](#how-it-is-built)
- [Set it up on Windows](#set-it-up-on-windows)
- [Settings reference](#settings-reference)
- [Admin panel](#admin-panel)
- [Tests](#tests)
- [Deploy for free](#deploy-for-free)
- [Limits of the free plans](#limits-of-the-free-plans)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Team](#team)

## About

Re-reading notes feels like studying, but it does little for memory. Recallo builds the study loop
around testing yourself instead:

1. **Upload** a PDF. Recallo splits it into topics and summarises each one.
2. **Test** yourself with a 10 question, 10 minute exam on a topic.
3. **Review** the explanation of every answer, and flip through flashcards made from your mistakes.
4. **Return** on the date Recallo gives you. A score of 8 out of 10 or more passes, and each pass
   pushes the next review further out. A lower score brings the topic back the next day.

It is meant for students, self-learners and professionals preparing from their own material.
Recallo began as a university group project by team Teapot 410.

## Features

| Area | What you can do |
| --- | --- |
| **Chat** | Ask study questions to an AI tutor. Chats are saved, searchable, and can be renamed or deleted. You can try it without signing in. |
| **Document chat** | Add PDFs, choose one, and ask about it, summarise it or get practice questions. |
| **Pins** | Select text in a chat, pin it, and jump back to the message later. |
| **Topics** | Topics and summaries generated from a PDF. Archive the ones you have finished. |
| **Study materials** | For each PDF, concepts with recommended YouTube videos (or search links without a key). |
| **Exams** | 10 multiple choice questions in 10 minutes, including questions you missed before. Answers are checked on the server. |
| **Results and flashcards** | Score, explanation of each answer, and a flashcard deck built from the exam. |
| **Spaced repetition** | Next review date based on the SM-2 method. |
| **Progress and study metrics** | Score history, streaks, strong and weak topics, upcoming reviews. |
| **Mind maps** | Turn a goal, a PDF, or both into an interactive study plan. Fold, zoom, tick off steps and ask about any box. |
| **To-do board and calendar** | Drag tasks between lists, set due dates, and see them on a calendar. |
| **PDF library** | Open, rename or delete every PDF you uploaded. |
| **Research workspace** | Containers of papers with six reports: paper analysis, literature matrix, research gaps, topic ideas, comparison and methodology. Export to PDF, Word, CSV and Excel (matrix). |
| **Account** | Email, Google or GitHub sign-in, password reset and change, profile picture, email preferences. |
| **Emails** | Optional exam result email and a daily reminder of topics that are due. |
| **Admin panel** | Manage students, admins, AI providers, keys, models, fallback order and limits. |
| **Look** | Gold and black design with dark and light themes, for desktop, tablet and phone. |

## How it is built

| Part | Technology |
| --- | --- |
| Website (`frontend/`) | React, Vite, React Router, Bootstrap, Recharts, Three.js |
| API (`backend/`) | Python, Flask, Gunicorn |
| Database, sign-in, files, vector search (`supabase/`) | Supabase (PostgreSQL with pgvector) |
| AI text | Groq, with Google Gemini and OpenRouter (optional) as backups |
| Embeddings | Google Gemini |

```
Browser ──► Supabase (sign-in, your own topics and to-dos, protected by row level security)
   │
   └────► Flask API ──► Groq / Gemini / OpenRouter
                   └──► Supabase (service role)
```

Everything that affects scores, exams or review dates goes through the API, which checks the login
token on every request.

```
backend/recallo/routes/     HTTP endpoints
backend/recallo/services/   business logic (AI, exams, reviews, mind maps, research, admin)
backend/tests/              automated tests with a fake AI
frontend/src/pages/         one file per screen
frontend/src/admin/         the admin panel
frontend/src/components/    shared pieces
supabase/migrations/        the database, one SQL file per change
render.yaml                 hosting on Render
.github/workflows/          tests on every pull request, and the daily reminder job
```

## Set it up on Windows

You need [Python 3.12](https://www.python.org/downloads/), [Node.js 22](https://nodejs.org/),
[Git](https://git-scm.com/), a free [Supabase](https://supabase.com) project, a
[Groq key](https://console.groq.com/keys) and a [Gemini key](https://aistudio.google.com/apikey).

```powershell
git clone https://github.com/faruq05/Recallo.git
cd Recallo
```

### 1. Database

In your Supabase project open **SQL Editor**. For each file in `supabase/migrations/`, oldest
first (the names start with the date), paste the whole file and press **Run**. Use a new, empty
project. Run each file once. When you update later, run only the new files.

### 2. API (first PowerShell window)

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
notepad .env          # fill in at least the four required values
.venv\Scripts\python app.py
```

The Supabase URL and the `service_role` key are under **Project Settings > API**.

### 3. Website (second PowerShell window)

```powershell
cd frontend
npm ci
copy .env.example .env
notepad .env          # Supabase URL and the public "anon" key
npm run dev
```

Open <http://localhost:5173> and sign up.

## Settings reference

API (`backend/.env`):

| Name | Needed | What it is |
| --- | --- | --- |
| `SUPABASE_URL` | Yes | Your project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Yes | Secret key. It bypasses all access rules, so keep it on the server |
| `GROQ_API_KEY` | Yes | AI text |
| `GEMINI_API_KEY` | Yes | Embeddings, and a backup for text |
| `OPENROUTER_API_KEY` | No | Last backup for text |
| `ALLOWED_ORIGINS`, `APP_URL` | Online | The website address |
| `YOUTUBE_API_KEY` | No | Real video recommendations ([YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com), 100 searches a day) |
| `RESEND_API_KEY`, `MAIL_FROM` | No | Email when hosted ([Resend](https://resend.com)). `MAIL_FROM` must be on a domain verified in Resend |
| `BREVO_API_KEY`, `MAIL_FROM` | No | Email when hosted, alternative to Resend ([Brevo](https://www.brevo.com)) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` | No | Any mail account with SMTP, such as your webmail (port 587 or 465). Works on your PC; Render's free plan blocks SMTP |
| `GMAIL_USER`, `GMAIL_APP_PASSWORD` | No | Gmail over SMTP when running on your PC |
| `CRON_SECRET` | No | Protects the daily reminder job |
| `ADMIN_SETUP_CODE`, `ADMIN_ENCRYPTION_KEY` | For the admin panel | Two different long random texts |
| `TRUSTED_PROXIES` | Online | `1` behind Render |

Website (`frontend/.env`): `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` (the public `anon` key,
never the secret one) and `VITE_API_URL`.

## Admin panel

The panel is at `/admin` on the same website, with a link at the bottom of the Developers page. It
has its own login, separate from student accounts.

1. Run all the migrations, including `20261224180000_admin.sql`.
2. Set `ADMIN_SETUP_CODE` and `ADMIN_ENCRYPTION_KEY`, then restart the API.
   `python -c "import secrets; print(secrets.token_urlsafe(32))"` makes a value.
3. Open `/admin`, enter the setup code and create the Master Admin. This works only once.

The Master Admin adds other admins, with the role Admin (chosen permissions) or Viewer (read only).
Providers, API keys, models, fallback order and limits can be changed there without a redeploy. The
keys and model names in `backend/.env` are only the starting values. Keys added in the panel are
encrypted with `ADMIN_ENCRYPTION_KEY`; if that changes, add them again. Each AI request is recorded
without its text, and each admin change is logged.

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

`render.yaml` describes both services on [Render](https://render.com).

1. **Rotate any key that was ever shared or committed** (see [Security](#security)).
2. Create a new, empty Supabase project and run every migration, as in step 1 of the setup.
3. In the Render dashboard choose **New > Blueprint**, pick this repository on the `main` branch,
   and fill in the values it asks for. Render generates `CRON_SECRET` and the two admin values.
4. In Supabase, **Authentication > URL Configuration**, set the Site URL to your website address
   and add `<website address>/signin` to the redirect URLs.
5. Check `<API address>/health`, then open the website, sign up, upload a PDF and take an exam.
6. Open `/admin` with the `ADMIN_SETUP_CODE` shown in the API service's environment in Render.

Optional:

- **Google or GitHub sign-in:** enable the provider in Supabase.
- **Emails:** add `RESEND_API_KEY` and `MAIL_FROM` to the API service. Resend is used first, then Brevo, then SMTP, then Gmail.
- **Sign-up and password reset emails:** Supabase sends these, not the API. Its built-in mail is only for testing, so
  add your mail account in Supabase under **Authentication > Emails > SMTP Settings**. This works on every Render plan.
- **Videos:** add `YOUTUBE_API_KEY` to the API service.
- **Daily reminders:** on GitHub add the repository variable `RECALLO_API_URL` and the secret
  `RECALLO_CRON_SECRET` (the `CRON_SECRET` value from Render).

## Limits of the free plans

- Render's free API sleeps after 15 idle minutes, so the first request can take about a minute.
- A free Supabase project pauses after a week without activity.
- Groq and Gemini have daily limits shared by all users. Recallo also limits each person per day
  (80 signed in, 15 signed out, 900 in total by default).
- Each kind of task goes to the free model that suits it and moves to the next when one is limited.
  The order starts as `ROUTES` in `backend/recallo/services/ai.py` and can be changed in the admin
  panel. Embeddings have no backup, because another model's vectors would not match stored ones.
- PDFs are limited to 5 MB (10 MB in the research workspace). Long PDFs are sampled for mind maps,
  and research papers are read in small steps the first time.

## Security

- Never commit `.env` files.
- Keys that were ever committed to this repository are still in its Git history. **Revoke them.**
  Deleting a file does not remove a key from history.
- The `service_role` key belongs only on the server.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| The API stops with "Missing settings" | Fill in the values it names in `backend/.env` |
| The website is blank or says settings are missing | Check `frontend/.env`, then restart `npm run dev` (online: redeploy the website) |
| "The AI service rejected Recallo's API key" | Replace the key |
| "All of Recallo's free AI models have reached their limits" | Wait for the time shown |
| A page reports a missing table or column | Run the migrations you have not run yet |

## Team

Teapot 410: Wahidul Islam Ziad, Abdur Rahman Galib and Omor Faruq. See the Developers page in the
app for who built what.
