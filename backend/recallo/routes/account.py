"""Notification settings and the daily reminder job."""
import hmac

from flask import Blueprint, g, jsonify, request

from ..auth import forget_logins, login_required
from ..errors import ApiError
from ..services import personalise, reminders
from ..services.account import delete_profile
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


@bp.get("/personalisation")
@login_required
def get_personalisation():
    return jsonify(personalise.load(services(), g.user.id))


@bp.put("/personalisation")
@login_required
def save_personalisation():
    return jsonify(personalise.save(services(), g.user.id, json_body()))


@bp.post("/account/delete")
@login_required
def delete_account():
    """Permanently delete the signed-in student. The password is checked again on the server."""
    body = json_body()
    password = body.get("password")
    if not isinstance(password, str):
        raise ApiError("Enter your password to delete your profile.", 400)
    delete_profile(services(), g.user, password)
    forget_logins(g.user.id)
    return jsonify({"deleted": True})


@bp.post("/tasks/reminders")
def run_reminders():
    secret = services().settings.cron_secret
    given = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if not secret or not hmac.compare_digest(given.encode(), secret.encode()):
        raise ApiError("Not allowed.", 403)
    return jsonify({"sent": reminders.send_due_reminders(services())})
