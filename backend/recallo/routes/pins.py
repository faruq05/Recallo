"""Text pinned from saved chats."""
from flask import Blueprint, g, jsonify

from ..auth import login_required
from ..errors import ApiError
from ..web import as_uuid, json_body, services

bp = Blueprint("pins", __name__, url_prefix="/api/pins")
MAX_TEXT = 2000
MAX_PINS = 200
FIELDS = "pin_id, conversation_id, message_id, role, text, created_at, conversations(title)"


@bp.get("")
@login_required
def list_pins():
    rows = services().db.table("pins").select(FIELDS).eq("user_id", g.user.id) \
        .order("created_at", desc=True).limit(MAX_PINS).execute().data
    for row in rows:
        row["title"] = (row.pop("conversations", None) or {}).get("title", "Chat")
    return jsonify(rows)


@bp.post("")
@login_required
def create_pin():
    body = json_body()
    message_id = as_uuid(body.get("message_id"), "message")
    role, text = body.get("role"), str(body.get("text") or "").strip()
    if role not in ("user", "ai"):
        raise ApiError("Unknown message type.")
    if not text:
        raise ApiError("Select some text to pin.")
    if len(text) > MAX_TEXT:
        raise ApiError("That selection is too long to pin. Choose a shorter part.")
    db = services().db
    message = db.table("chat_logs").select("conversation_id").eq("message_id", message_id) \
        .eq("user_id", g.user.id).execute().data
    if not message:
        raise ApiError("That message was not found.", 404)
    if len(db.table("pins").select("pin_id").eq("user_id", g.user.id).execute().data) >= MAX_PINS:
        raise ApiError(f"You can keep {MAX_PINS} pins. Remove some to add more.", 409)
    row = db.table("pins").insert({
        "user_id": g.user.id, "conversation_id": message[0]["conversation_id"], "message_id": message_id,
        "role": role, "text": text}).execute().data[0]
    return jsonify({"pin_id": row["pin_id"]}), 201


@bp.delete("/<uuid:pin_id>")
@login_required
def delete_pin(pin_id):
    services().db.table("pins").delete().eq("pin_id", str(pin_id)).eq("user_id", g.user.id).execute()
    return jsonify({"message": "Pin removed."})
