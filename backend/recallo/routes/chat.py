"""Chat (open to everyone), saved conversations and chat documents."""
from flask import Blueprint, g, jsonify

from ..auth import current_user, login_required
from ..errors import ApiError
from ..services import chat, documents, library
from ..services.limits import use_ai
from ..web import as_uuid, json_body, read_pdf_upload, services

bp = Blueprint("chat", __name__, url_prefix="/api")


@bp.post("/chat")
def send_message():
    body = json_body()
    message = str(body.get("message") or "").strip()
    if not message:
        raise ApiError("Type a message first.")
    if len(message) > chat.MAX_MESSAGE:
        raise ApiError("That message is too long.")
    mode = body.get("mode") or "chat"
    if mode not in ("chat", "document"):
        raise ApiError("Unknown chat mode.")
    user = current_user()
    if mode == "document" and not user:
        raise ApiError("Please sign in to chat with your documents.", 401)
    map_id, node_id = body.get("map_id"), body.get("node_id")
    if map_id:
        if not user:
            raise ApiError("Please sign in to ask about a mind map.", 401)
        map_id = as_uuid(map_id, "mind map")
        if type(node_id) is not int:
            raise ApiError("Choose a box on the mind map first.")
    conversation_id = body.get("conversation_id")
    use_ai(user, feature="documents" if mode == "document" else "chat")
    return jsonify(chat.reply(
        services(), user_id=user.id if user else None, message=message, mode=mode,
        conversation_id=as_uuid(conversation_id, "conversation") if conversation_id and user else None,
        anonymous_history=body.get("history"),
        file_id=as_uuid(body["file_id"], "document") if body.get("file_id") else None,
        map_node=(map_id, node_id) if map_id else None,
    ))


@bp.get("/conversations")
@login_required
def list_conversations():
    rows = services().db.table("conversations").select("conversation_id, title, created_at, updated_at") \
        .eq("user_id", g.user.id).order("updated_at", desc=True).limit(200).execute().data
    return jsonify(rows)


@bp.get("/conversations/<uuid:conversation_id>/logs")
@login_required
def conversation_logs(conversation_id):
    app = services()
    chat.owned_conversation(app, g.user.id, str(conversation_id))
    rows = app.db.table("chat_logs").select("message_id, user_message, response_message, created_at") \
        .eq("conversation_id", str(conversation_id)).order("created_at").limit(500).execute().data
    return jsonify(rows)


@bp.put("/conversations/<uuid:conversation_id>")
@login_required
def rename_conversation(conversation_id):
    title = str(json_body().get("title") or "").strip()
    if not title:
        raise ApiError("A title is required.")
    app = services()
    chat.owned_conversation(app, g.user.id, str(conversation_id))
    app.db.table("conversations").update({"title": title[:120]}) \
        .eq("conversation_id", str(conversation_id)).execute()
    return jsonify({"message": "Conversation renamed."})


@bp.delete("/conversations/<uuid:conversation_id>")
@login_required
def delete_conversation(conversation_id):
    app = services()
    chat.owned_conversation(app, g.user.id, str(conversation_id))
    app.db.table("conversations").delete().eq("conversation_id", str(conversation_id)).execute()
    return jsonify({"message": "Conversation deleted."})


@bp.get("/documents")
@login_required
def list_documents():
    return jsonify(documents.list_documents(services(), g.user.id))


@bp.post("/documents")
@login_required
def upload_document():
    name, data = read_pdf_upload()
    use_ai(g.user, feature="documents")
    return jsonify(documents.save_document(services(), g.user.id, name, data)), 201


@bp.delete("/documents/<uuid:file_id>")
@login_required
def delete_document(file_id):
    deleted = services().db.table("files").delete().eq("id", str(file_id)).eq("user_id", g.user.id) \
        .eq("kind", "chat").execute().data
    if deleted:
        library.forget(services(), g.user.id, str(file_id))
    return jsonify({"message": "Document deleted."})
