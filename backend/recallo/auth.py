"""The user's identity always comes from their verified Supabase login token."""
import hashlib
import logging
import time
from dataclasses import dataclass
from functools import wraps

from flask import g, request

from .errors import ApiError
from .web import services

log = logging.getLogger(__name__)
_CACHE_SECONDS = 60
_cache: dict = {}


@dataclass(frozen=True)
class User:
    id: str
    email: str | None


def _verify(token: str) -> User:
    key = hashlib.sha256(token.encode()).hexdigest()
    hit = _cache.get(key)
    if hit and hit[1] > time.monotonic():
        return hit[0]
    try:
        response = services().db.auth.get_user(token)
    except Exception as error:
        log.info("Rejected login token: %s", type(error).__name__)
        raise ApiError("Your session has expired. Please sign in again.", 401) from error
    if not response or not response.user:
        raise ApiError("Your session has expired. Please sign in again.", 401)
    user = User(response.user.id, response.user.email)
    if len(_cache) > 1000:
        _cache.clear()
    _cache[key] = (user, time.monotonic() + _CACHE_SECONDS)
    return user


def current_user() -> User | None:
    user = signed_in()
    if not user:
        return None
    # The AI usage log and the limits read these.
    g.account = services().accounts.active(user.id)
    g.user = user
    return user


def signed_in() -> User | None:
    """Who the login token belongs to, without the checks that are only about students."""
    header = request.headers.get("Authorization", "")
    return _verify(header[7:]) if header.startswith("Bearer ") else None


def forget_logins(user_id: str) -> None:
    """Stop trusting tokens checked in the last minute, after a suspension or a password reset."""
    for key, (user, _) in list(_cache.items()):
        if user.id == user_id:
            _cache.pop(key, None)


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            raise ApiError("Please sign in to continue.", 401)
        return view(*args, **kwargs)

    return wrapper
