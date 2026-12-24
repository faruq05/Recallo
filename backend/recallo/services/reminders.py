"""Daily reminder emails, triggered once a day by a scheduler."""
from . import emails
from .reviews import today


def send_due_reminders(app) -> int:
    if not app.mailer.enabled:
        return 0
    day = today().isoformat()
    due = app.db.table("user_topic_review_features").select("user_id, topic_id, last_reminded_on") \
        .lte("next_review_date", day).limit(2000).execute().data
    by_user: dict = {}
    for row in due:
        if row["last_reminded_on"] != day:
            by_user.setdefault(row["user_id"], []).append(row["topic_id"])

    sent = 0
    for user_id, topic_ids in by_user.items():
        prefs = app.db.table("user_settings").select("daily_reminders").eq("user_id", user_id).execute().data
        if prefs and not prefs[0]["daily_reminders"]:
            continue
        user = app.db.table("users").select("name, email").eq("user_id", user_id).execute().data
        topics = app.db.table("topics").select("title").in_("topic_id", topic_ids) \
            .eq("archive_status", "not_archived").execute().data
        if not user or not topics:
            continue
        subject, html = emails.review_reminder(user[0]["name"], [t["title"] for t in topics], app.settings.app_url)
        if app.mailer.send(user[0]["email"], subject, html):
            sent += 1
            app.db.table("user_topic_review_features").update({"last_reminded_on": day}) \
                .eq("user_id", user_id).in_("topic_id", topic_ids).execute()
    return sent
