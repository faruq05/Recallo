"""Who may use the admin panel. Admin accounts are Supabase logins of their own, separate from students."""
import hmac
import logging
import re
import time

import requests
from postgrest.exceptions import APIError
from supabase import AuthApiError

from ...auth import forget_logins
from ...errors import ApiError
from .. import emails
from . import activity, checks

log = logging.getLogger(__name__)
# What an Admin can be allowed to change. The Master Admin may do everything, a Viewer nothing.
PERMISSIONS = {
    "keys": "AI providers and API keys",
    "models": "Models and routing",
    "limits": "Usage limits and settings",
    "students": "Students",
}
ROLES = {"master": "Master Admin", "admin": "Admin", "viewer": "Viewer"}
MIN_PASSWORD = 10
FOREVER = "876000h"
_SEEN_EVERY = 300
_seen = {}


def public(row: dict) -> dict:
    return {key: row[key] for key in ("user_id", "name", "email", "role", "permissions", "active",
                                      "must_change_password", "last_seen_at", "created_at")}


def find(app, user_id: str) -> dict | None:
    rows = app.db.table("admin_members").select("*").eq("user_id", user_id).execute().data
    return rows[0] if rows else None


def seen(app, member: dict) -> None:
    """Remember the last visit, without a write on every request."""
    if time.monotonic() - _seen.get(member["user_id"], -_SEEN_EVERY) >= _SEEN_EVERY:
        _seen[member["user_id"]] = time.monotonic()
        app.db.table("admin_members").update({"last_seen_at": "now"}).eq("user_id", member["user_id"]).execute()


def may(member: dict, permission: str) -> bool:
    return member["role"] == "master" or (member["role"] == "admin" and permission in member["permissions"])


# Setting up --------------------------------------------------------------------------

def needs_setup(app) -> bool:
    return not app.db.table("admin_members").select("user_id").eq("role", "master").limit(1).execute().data


def set_up(app, body: dict) -> None:
    """Create the Master Admin. Works once, and only for someone who knows the server's setup code."""
    if not needs_setup(app):
        raise ApiError("The Master Admin already exists. Please sign in.", 409)
    code = app.settings.admin_setup_code
    if len(code) < 8:
        raise ApiError("Set ADMIN_SETUP_CODE on the server first, with at least 8 characters.", 503)
    if not hmac.compare_digest(str(body.get("code") or "").strip().encode(), code.encode()):
        log.warning("Someone tried to set up the admin panel with a wrong code")
        time.sleep(1)
        raise ApiError("That setup code is not right.", 403)
    name, email, password = _name(body), _email(body), _password(body.get("password"))
    member = _create(app, name, email, password, role="master", permissions=[], must_change_password=False)
    activity.record(app, member, "members", "Set up the admin panel", email)


def _name(body: dict) -> str:
    return checks.text(body, "name", "Name", 80)


def _email(body: dict) -> str:
    email = checks.text(body, "email", "Email", 200).lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ApiError("Enter a valid email address.")
    return email


def _password(value) -> str:
    if not isinstance(value, str) or len(value) < MIN_PASSWORD:
        raise ApiError(f"The password needs at least {MIN_PASSWORD} characters.")
    if len(value.encode()) > 72:
        raise ApiError("That password is too long.")
    return value


def _auth(action, *args):
    try:
        return action(*args)
    except AuthApiError as error:
        if error.code == "email_exists" or "already been registered" in error.message:
            raise ApiError("That email already has a Recallo account. Admin accounts are separate from student "
                           "accounts, so use another email.", 409) from error
        raise ApiError(error.message, 400) from error


def _create(app, name: str, email: str, password: str, **values) -> dict:
    user = _auth(app.db.auth.admin.create_user, {
        "email": email, "password": password, "email_confirm": True, "user_metadata": {"full_name": name}}).user
    try:
        return app.db.table("admin_members").insert(
            {"user_id": user.id, "name": name, "email": email, **values}).execute().data[0]
    except APIError as error:
        app.db.auth.admin.delete_user(user.id)
        if error.code == "23505":
            raise ApiError("The Master Admin already exists. Please sign in.", 409) from error
        raise


# Managing members (Master Admin only) --------------------------------------------------

def everyone(app) -> list:
    rows = app.db.table("admin_members").select("*").order("created_at").execute().data
    return [public(row) for row in rows]


def _role(body: dict) -> dict:
    if body.get("role") not in ("admin", "viewer"):
        raise ApiError("Choose Admin or Viewer.")
    permissions = checks.choices(body.get("permissions") or [], tuple(PERMISSIONS), "permissions")
    return {"role": body["role"], "permissions": permissions if body["role"] == "admin" else []}


def invite(app, actor: dict, body: dict) -> dict:
    name, email, role = _name(body), _email(body), _role(body)
    member = _create(app, name, email, _password(body.get("password")), must_change_password=True, **role)
    activity.record(app, actor, "members", f"Added a new {ROLES[role['role']]}", email)
    app.mailer.send_later(email, *emails.admin_invite(name, actor["name"], ROLES[role["role"]], app.settings.app_url))
    return {**public(member), "emailed": app.mailer.enabled}


def _other(app, user_id: str) -> dict:
    member = find(app, user_id)
    if not member:
        raise ApiError("That admin no longer exists.", 404)
    if member["role"] == "master":
        raise ApiError("The Master Admin cannot be changed here.", 403)
    return member


def _save(app, user_id: str, values: dict) -> dict:
    return public(app.db.table("admin_members").update(values).eq("user_id", user_id).execute().data[0])


def change(app, actor: dict, user_id: str, body: dict) -> dict:
    member = _other(app, user_id)
    values, done = {}, []
    if "name" in body and _name(body) != member["name"]:
        values["name"] = _name(body)
        done.append(f"Renamed to {values['name']}")
    if "role" in body or "permissions" in body:
        role = _role({"role": member["role"], "permissions": member["permissions"], **body})
        if role != {key: member[key] for key in role}:
            values.update(role)
            allowed = ", ".join(PERMISSIONS[p] for p in role["permissions"]) or "read only"
            done.append(f"Changed access to {ROLES[role['role']]} ({allowed})")
    if "active" in body:
        active = checks.flag(body, "active", "Active")
        if active != member["active"]:
            values["active"] = active
            done.append("Reactivated" if active else "Deactivated")
    if not values:
        return public(member)
    saved = _save(app, user_id, values)
    if "active" in values:
        _auth(app.db.auth.admin.update_user_by_id, user_id, {"ban_duration": "none" if values["active"] else FOREVER})
        if not values["active"]:
            sign_out(app, user_id)
    for action in done:
        activity.record(app, actor, "members", action, member["email"])
    return saved


def reset_password(app, actor: dict, user_id: str, body: dict) -> None:
    member = _other(app, user_id)
    _auth(app.db.auth.admin.update_user_by_id, user_id, {"password": _password(body.get("password"))})
    _save(app, user_id, {"must_change_password": True})
    sign_out(app, user_id)
    activity.record(app, actor, "members", "Reset the password", member["email"])


def remove(app, actor: dict, user_id: str) -> None:
    member = _other(app, user_id)
    sign_out(app, user_id)
    app.db.auth.admin.delete_user(user_id)
    activity.record(app, actor, "members", "Removed an admin", member["email"])


def sign_out(app, user_id: str) -> None:
    """End every session of an account, on every device."""
    app.db.rpc("admin_end_sessions", {"p_user": user_id}).execute()
    forget_logins(user_id)


# Your own account ----------------------------------------------------------------------

def rename_self(app, actor: dict, body: dict) -> dict:
    return _save(app, actor["user_id"], {"name": _name(body)})


def change_own_password(app, actor: dict, body: dict) -> None:
    settings = app.settings
    check = requests.post(
        f"{settings.supabase_url}/auth/v1/token?grant_type=password", timeout=20,
        headers={"apikey": settings.supabase_service_key},
        json={"email": actor["email"], "password": str(body.get("current") or "")})
    if check.status_code == 429:
        raise ApiError("Too many attempts. Please wait a minute and try again.", 429)
    if not check.ok:
        raise ApiError("Your current password is not right.")
    password = _password(body.get("password"))
    if password == body.get("current"):
        raise ApiError("Choose a password you are not using now.")
    _auth(app.db.auth.admin.update_user_by_id, actor["user_id"], {"password": password})
    _save(app, actor["user_id"], {"must_change_password": False})
    activity.record(app, actor, "members", "Changed their own password", actor["email"])
