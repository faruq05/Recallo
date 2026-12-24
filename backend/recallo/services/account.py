"""Deleting a student's profile: check the password, remove stored PDFs, then the login.

Everything else (topics, scores, chats, to-dos, flashcards, mind maps, research) is removed by the
database, because each table references the user with ON DELETE CASCADE.
"""
import logging

import requests

from ..errors import ApiError

log = logging.getLogger(__name__)
# Where stored PDF copies are kept, one folder per user: <bucket>/<user id>/...
BUCKETS = ("pdfs", "research")


def password_is_right(app, email: str, password: str) -> bool:
    """Ask Supabase to check the password, without starting a session for the user."""
    settings = app.settings
    try:
        response = requests.post(
            f"{settings.supabase_url}/auth/v1/token", params={"grant_type": "password"},
            headers={"apikey": settings.supabase_service_key},
            json={"email": email, "password": password}, timeout=20)
    except requests.RequestException as error:
        log.warning("Could not reach the login service: %s", type(error).__name__)
        raise ApiError("Could not check your password. Please try again.", 503) from error
    if response.status_code == 200:
        return True
    if response.status_code in (400, 401, 403):
        return False
    raise ApiError("Could not check your password. Please try again.", 503)


def remove_stored_copies(app, user_id: str) -> None:
    """Remove this user's stored PDFs first. If that fails, nothing is deleted and they can retry."""
    for bucket in BUCKETS:
        try:
            objects = app.db.storage.from_(bucket).list(user_id)
            paths = [f"{user_id}/{item['name']}" for item in objects if item.get("name")]
            if paths:
                app.db.storage.from_(bucket).remove(paths)
        except Exception as error:
            log.warning("Could not remove stored files: %s", type(error).__name__)
            raise ApiError("Could not remove your stored files, so nothing was deleted. Please try again.", 503) from error


def delete_profile(app, user, password: str) -> None:
    if not password:
        raise ApiError("Enter your password to delete your profile.", 400)
    if not user.email:
        raise ApiError("This account has no email address to confirm with.", 400)
    if not password_is_right(app, user.email, password):
        raise ApiError("That password is not right. Nothing was deleted.", 403)
    remove_stored_copies(app, user.id)
    app.db.auth.admin.delete_user(user.id)
