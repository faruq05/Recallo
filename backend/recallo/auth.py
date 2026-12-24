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
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    return _verify(header[7:])


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            raise ApiError("Please sign in to continue.", 401)
        g.user = user
        return view(*args, **kwargs)

    return wrapper
