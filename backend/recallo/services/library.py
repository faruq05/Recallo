"""The stored copies of uploaded PDFs."""
import logging

from ..errors import ApiError

log = logging.getLogger(__name__)
BUCKET = "pdfs"
# Supabase's free plan has 1 GB of storage for everyone together.
MAX_USER_BYTES = 100 * 1024 * 1024
LINK_SECONDS = 300


def _path(user_id: str, file_id: str) -> str:
    return f"{user_id}/{file_id}.pdf"


def keep(app, user_id: str, file_id: str, data: bytes) -> None:
    """Store a copy. Studying works without one, so a failure never fails the upload."""
    try:
        rows = app.db.table("files").select("size").eq("user_id", user_id).execute().data
        if sum(row["size"] or 0 for row in rows) + len(data) > MAX_USER_BYTES:
            return
        app.db.storage.from_(BUCKET).upload(_path(user_id, file_id), data, {"content-type": "application/pdf"})
        app.db.table("files").update({"size": len(data)}).eq("id", file_id).execute()
    except Exception as error:
        log.warning("Could not store a PDF copy: %s", type(error).__name__)


def forget(app, user_id: str, file_id: str) -> None:
    try:
        app.db.storage.from_(BUCKET).remove([_path(user_id, file_id)])
    except Exception as error:
        log.warning("Could not remove a stored PDF: %s", type(error).__name__)


def owned_file(app, user_id: str, file_id: str) -> dict:
    rows = app.db.table("files").select("id, name, kind, size").eq("id", file_id) \
        .eq("user_id", user_id).execute().data
    if not rows:
        raise ApiError("That file was not found.", 404)
    return rows[0]


def list_files(app, user_id: str) -> list:
    rows = app.db.table("files").select("id, name, kind, size, created_at, topics(count)") \
        .eq("user_id", user_id).order("created_at", desc=True).limit(500).execute().data
    for row in rows:
        counted = row.pop("topics", None)
        row["topic_count"] = counted[0]["count"] if counted else 0
    return rows


def link(app, user_id: str, file_id: str) -> str:
    if not owned_file(app, user_id, file_id)["size"]:
        raise ApiError("There is no stored copy of this file. Delete it and upload it again to keep one.", 404)
    return app.db.storage.from_(BUCKET).create_signed_url(_path(user_id, file_id), LINK_SECONDS)["signedURL"]


def rename(app, user_id: str, file_id: str, name: str) -> None:
    owned_file(app, user_id, file_id)
    app.db.table("files").update({"name": name}).eq("id", file_id).execute()
    app.db.table("topics").update({"file_name": name}).eq("file_id", file_id).execute()


def delete(app, user_id: str, file_id: str) -> None:
    """Remove a file with everything made from its text: chunks, topics and their exam history."""
    owned_file(app, user_id, file_id)
    forget(app, user_id, file_id)
    app.db.table("files").delete().eq("id", file_id).execute()
