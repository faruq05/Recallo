"""Stored copies of research PDFs, in a private bucket only the backend can reach."""
import logging

log = logging.getLogger(__name__)
BUCKET = "research"
LINK_SECONDS = 600


def path(user_id: str, paper_id: str) -> str:
    return f"{user_id}/{paper_id}.pdf"


def keep(app, user_id: str, paper_id: str, data: bytes) -> None:
    app.db.storage.from_(BUCKET).upload(path(user_id, paper_id), data, {"content-type": "application/pdf"})


def forget(app, user_id: str, paper_ids: list) -> None:
    if not paper_ids:
        return
    try:
        app.db.storage.from_(BUCKET).remove([path(user_id, p) for p in paper_ids])
    except Exception as error:
        log.warning("Could not remove stored papers: %s", type(error).__name__)


def link(app, user_id: str, paper_id: str) -> str:
    return app.db.storage.from_(BUCKET).create_signed_url(path(user_id, paper_id), LINK_SECONDS)["signedURL"]
