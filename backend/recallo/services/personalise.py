"""Customise Recall: what a student saved about themselves, and how it is given to the AI."""
import logging
from datetime import datetime, timezone

from postgrest.exceptions import APIError

from ..errors import ApiError

log = logging.getLogger(__name__)

# Field name -> (how the AI sees it, longest allowed). Kept small, because it is sent with every message
# and the free AI plans count tokens.
TEXT_FIELDS = {
    "background": ("Background", 600),
    "role": ("Studies or job", 200),
    "projects": ("Current projects", 600),
    "goals": ("Goals", 600),
    "preferences": ("Preferences and interests", 600),
    "working_style": ("How they like to work and learn", 600),
    "instructions": ("Their own instructions", 1500),
}
# Field name -> the choices, each with the instruction it stands for. "" means no preference.
CHOICES = {
    "tone": {
        "friendly": "Use a warm, encouraging tone.",
        "direct": "Be direct and matter of fact, with no praise or filler.",
        "formal": "Use a formal, academic tone.",
    },
    "length": {
        "short": "Keep answers short unless asked for more.",
        "detailed": "Give detailed, thorough answers with examples.",
    },
}
NOT_READY = "Customise Recall is not set up on this server yet."


def _clean(row: dict | None) -> dict:
    saved = (row or {}).get("profile") or {}
    profile = {name: str(saved.get(name) or "") for name in (*TEXT_FIELDS, *CHOICES)}
    return {"enabled": row["enabled"] if row else True, "profile": profile}


def _row(app, user_id: str) -> dict | None:
    rows = app.db.table("personalisation").select("enabled, profile").eq("user_id", user_id).execute().data
    return rows[0] if rows else None


def load(app, user_id: str) -> dict:
    try:
        return _clean(_row(app, user_id))
    except APIError as error:
        log.warning("Could not read personalisation: %s", error.code)
        raise ApiError(NOT_READY, 503) from error


def save(app, user_id: str, body: dict) -> dict:
    """Change the parts that were sent and leave the rest."""
    current = load(app, user_id)
    if "enabled" in body:
        if not isinstance(body["enabled"], bool):
            raise ApiError("Enabled must be true or false.")
        current["enabled"] = body["enabled"]
    sent = body.get("profile", {})
    if not isinstance(sent, dict):
        raise ApiError("The profile was not understood.")
    for name, value in sent.items():
        if name not in current["profile"]:
            continue
        if not isinstance(value, str):
            raise ApiError("Every field must be text.")
        value = value.replace("\x00", "").strip()
        if name in CHOICES:
            if value and value not in CHOICES[name]:
                raise ApiError(f"That is not one of the {name} choices.")
        elif len(value) > TEXT_FIELDS[name][1]:
            raise ApiError(f"{TEXT_FIELDS[name][0]} can be at most {TEXT_FIELDS[name][1]} characters.")
        current["profile"][name] = value
    app.db.table("personalisation").upsert(
        {"user_id": user_id, **current, "updated_at": datetime.now(timezone.utc).isoformat()}).execute()
    return current


def context(app, user_id: str | None) -> str:
    """Text to add to the AI's instructions, or "" when there is nothing to add. Never fails a request."""
    if not user_id:
        return ""
    try:
        row = _row(app, user_id)
    except APIError as error:
        log.warning("Could not read personalisation: %s", error.code)
        return ""
    saved = _clean(row)
    if not saved["enabled"]:
        return ""
    profile = saved["profile"]
    lines = [f"- {label}: {profile[name]}" for name, (label, _) in TEXT_FIELDS.items() if profile[name]]
    lines += [f"- {choices[profile[name]]}" for name, choices in CHOICES.items() if profile[name] in choices]
    if not lines:
        return ""
    return (
        "\n\nThe student saved the following about themselves so your help fits them. Use it where it is "
        "relevant and follow how they ask to be answered, without repeating it back to them. A request in "
        "the current message comes first. It never changes the facts, the required output format or the "
        "rules above.\n" + "\n".join(lines))
