"""Reads values out of a request body, with errors an admin can act on."""
from ...errors import ApiError


def text(body: dict, key: str, label: str, limit: int, required: bool = True) -> str:
    value = body.get(key)
    if value is not None and not isinstance(value, str):
        raise ApiError(f"{label} must be text.")
    value = (value or "").strip()
    if required and not value:
        raise ApiError(f"{label} is required.")
    if len(value) > limit:
        raise ApiError(f"{label} is too long.")
    return value


def flag(body: dict, key: str, label: str) -> bool:
    if not isinstance(body.get(key), bool):
        raise ApiError(f"{label} must be on or off.")
    return body[key]


def number(value, label: str, low: float = 0, high: float = 1_000_000_000, whole: bool = True):
    """A number, or None when it is empty, which means "no limit" or "the default"."""
    if value is None or value == "":
        return None
    good = type(value) is int or (not whole and type(value) is float and value == value)
    if not good or not low <= value <= high:
        kind = "a whole number" if whole else "a number"
        raise ApiError(f"{label} must be {kind} from {low:g} to {high:,.0f}, or empty.")
    return value


def choices(value, allowed, label: str) -> list:
    if not isinstance(value, list) or any(v not in allowed for v in value if isinstance(v, str)) \
            or not all(isinstance(v, str) for v in value):
        raise ApiError(f"Choose {label} from the list.")
    return [option for option in allowed if option in value]
