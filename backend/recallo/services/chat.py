"""Conversations. Memory is per conversation and never shared between users."""
from datetime import datetime, timezone

from ..errors import ApiError
from . import documents, mindmaps, personalise
from .ai import STYLE

SYSTEM_PROMPT = (
    "You are Recallo, an AI study companion. Explain things clearly and in a friendly tone, as to a "
    "student. Break hard topics into steps and use real-life examples. When useful, suggest what to "
    "search for on YouTube to learn more, without inventing links. " + STYLE)
HISTORY_TURNS = 8
MAX_MESSAGE = 8000


def clean_history(raw) -> list:
    """History sent by signed-out visitors, whose chats are not stored on the server."""
    if not isinstance(raw, list):
        return []
    history = []
    for item in raw[-HISTORY_TURNS * 2:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") \
                and isinstance(item.get("content"), str):
            history.append({"role": item["role"], "content": item["content"][:4000]})
    return history


def owned_conversation(app, user_id: str, conversation_id: str) -> dict:
    rows = app.db.table("conversations").select("*").eq("conversation_id", conversation_id) \
        .eq("user_id", user_id).execute().data
    if not rows:
        raise ApiError("That conversation was not found.", 404)
    return rows[0]


def stored_history(app, conversation_id: str) -> list:
    rows = app.db.table("chat_logs").select("user_message, response_message") \
        .eq("conversation_id", conversation_id).order("created_at", desc=True) \
        .limit(HISTORY_TURNS).execute().data
    history = []
    for row in reversed(rows):
        history.append({"role": "user", "content": row["user_message"][:4000]})
        history.append({"role": "assistant", "content": row["response_message"][:4000]})
    return history


def _title_for(app, message: str) -> str:
    try:
        title = app.llm.ask(
            "Write a title of 3 to 6 words for a chat that starts with this message. Reply with the "
            f"title only, without quotes.\n\n{message[:1000]}", max_tokens=300, feature="helpers")
        return title.strip().strip('"').splitlines()[0][:80]
    except ApiError:
        return message.strip().splitlines()[0][:60]


def reply(app, *, user_id, message: str, mode: str, conversation_id, anonymous_history, file_id=None,
          map_node=None) -> dict:
    """Answer a message and save it. map_node is the (map ID, node ID) being asked about, if any."""
    if user_id and conversation_id:
        owned_conversation(app, user_id, conversation_id)
        history = stored_history(app, conversation_id)
    else:
        history = [] if user_id else clean_history(anonymous_history)

    about_student = personalise.context(app, user_id)
    title, system = None, SYSTEM_PROMPT + about_student
    if map_node:
        title, about = mindmaps.node_context(app, user_id, *map_node)
        system += "\n\n" + about

    if mode == "document":
        answer = documents.document_reply(app, user_id, message, history, file_id, about_student)
    else:
        answer = app.llm.complete(
            [{"role": "system", "content": system}, *history, {"role": "user", "content": message}])

    if not user_id:
        return {"response": answer, "conversation_id": None}

    now = datetime.now(timezone.utc).isoformat()
    if not conversation_id:
        title = title or _title_for(app, message)
        conversation_id = app.db.table("conversations").insert(
            {"user_id": user_id, "title": title}).execute().data[0]["conversation_id"]
    saved = app.db.table("chat_logs").insert({
        "conversation_id": conversation_id, "user_id": user_id,
        "user_message": message, "response_message": answer}).execute().data[0]
    app.db.table("conversations").update({"updated_at": now}).eq("conversation_id", conversation_id).execute()
    return {"response": answer, "conversation_id": conversation_id, "title": title,
            "message_id": saved["message_id"]}
