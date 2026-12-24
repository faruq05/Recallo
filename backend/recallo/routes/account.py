"""Notification settings and the daily reminder job."""
import hmac

from flask import Blueprint, g, jsonify, request

from ..auth import login_required
from ..errors import ApiError
from ..services import reminders
from ..web import json_body, services

bp = Blueprint("account", __name__, url_prefix="/api")
SETTINGS = ("email_results", "daily_reminders")


def _current(user_id):
    rows = services().db.table("user_settings").select(", ".join(SETTINGS)) \
        .eq("user_id", user_id).execute().data
    return rows[0] if rows else {name: True for name in SETTINGS}


@bp.get("/settings")
@login_required
def get_settings():
    return jsonify({**_current(g.user.id), "email_available": services().mailer.enabled})


@bp.put("/settings")
@login_required
def save_settings():
    body = json_body()
    values = _current(g.user.id)
    for name in SETTINGS:
        if name in body:
            if not isinstance(body[name], bool):
                raise ApiError("Settings must be true or false.")
            values[name] = body[name]
    services().db.table("user_settings").upsert({"user_id": g.user.id, **values}).execute()
    return jsonify(values)


@bp.post("/tasks/reminders")
def run_reminders():
    secret = services().settings.cron_secret
    given = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if not secret or not hmac.compare_digest(given.encode(), secret.encode()):
        raise ApiError("Not allowed.", 403)
    return jsonify({"sent": reminders.send_due_reminders(services())})
