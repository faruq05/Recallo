"""Email wording. Everything that came from a user or the AI is escaped."""
from html import escape


def _wrap(title: str, body: str, link: str, button: str) -> str:
    return (
        '<div style="font-family:Arial,sans-serif;color:#222;max-width:560px;margin:auto;padding:24px">'
        f'<h2 style="color:#b97a00">{escape(title)}</h2>{body}'
        f'<p><a href="{escape(link)}" style="background:#e49c00;color:#fff;padding:10px 18px;'
        f'border-radius:6px;text-decoration:none">{escape(button)}</a></p>'
        "<p>The Recallo team</p></div>"
    )


def exam_result(name, topic, score, mistakes, total, review_date, app_url):
    body = (
        f"<p>Hello {escape(name or 'there')},</p>"
        f"<p>You scored <strong>{score:g} / 10</strong> on <strong>{escape(topic)}</strong> "
        f"and missed {mistakes} of {total} questions.</p>"
        f"<p>Your next review is on <strong>{review_date:%d %B %Y}</strong>.</p>"
    )
    return f"Your quiz result: {topic}", _wrap("Quiz completed", body, f"{app_url}/progress", "See your progress")


def review_reminder(name, topics, app_url):
    items = "".join(f"<li>{escape(t)}</li>" for t in topics)
    body = f"<p>Hello {escape(name or 'there')},</p><p>These topics are due for review:</p><ul>{items}</ul>"
    return "Time to review", _wrap("Time to review", body, f"{app_url}/studymetrics", "Review now")


def admin_invite(name, inviter, role, app_url):
    body = (
        f"<p>Hello {escape(name)},</p>"
        f"<p>{escape(inviter)} added you to the Recallo admin panel as {escape(role)}. Ask them for your first "
        "password. You will choose your own when you sign in.</p>"
    )
    return "You are now a Recallo admin", _wrap("Welcome to the admin panel", body, f"{app_url}/admin", "Open the admin panel")
