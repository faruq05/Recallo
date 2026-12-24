"""Uploading research papers: page by page text, so findings can cite a page."""
import hashlib
import io
import logging
import re

from pypdf import PdfReader

from ...errors import ApiError
from . import containers, storage

log = logging.getLogger(__name__)
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 150
MAX_CHARS = 400_000
MAX_PAPERS = 30
# Supabase's free plan has 1 GB of storage for everyone together.
MAX_USER_BYTES = 150 * 1024 * 1024
FIELDS = "id, container_id, filename, title, authors, year, page_count, size, status, error, created_at"


def read_pages(data: bytes) -> tuple:
    """Return (page texts, document information) or raise a message the user can act on."""
    try:
        reader = PdfReader(io.BytesIO(data))
        count = len(reader.pages)
        if count > MAX_PAGES:
            raise ApiError(f"This PDF has {count} pages. The limit is {MAX_PAGES}.")
        pages = [(page.extract_text() or "").replace("\x00", "").strip() for page in reader.pages]
        info = reader.metadata or {}
        meta = {key: str(info.get(f"/{key.title()}") or "").replace("\x00", "").strip()
                for key in ("title", "author")}
    except ApiError:
        raise
    except Exception as error:
        log.info("Unreadable PDF: %s", type(error).__name__)
        raise ApiError("This PDF could not be read. It may be damaged or password protected.") from error
    if not any(pages):
        raise ApiError("No text was found in this PDF. Scanned pages are not supported.")
    if sum(map(len, pages)) > MAX_CHARS:
        raise ApiError("This PDF has too much text. Please upload a shorter one.")
    return pages, meta


def guess_title(meta_title: str, first_page: str, filename: str) -> str:
    """A first guess, replaced by what the AI reads when the paper is analysed."""
    if len(meta_title) > 8 and not re.search(r"\.(pdf|docx?|tex|dvi)$|^(untitled|microsoft word)", meta_title, re.I):
        return meta_title[:300]
    for line in first_page.splitlines()[:8]:
        line = " ".join(line.split())
        if 15 <= len(line) <= 200 and not re.match(r"(arxiv|doi|http|proceedings|journal|vol\.)", line, re.I):
            return line
    return re.sub(r"\.pdf$", "", filename, flags=re.I).replace("_", " ")[:300]


def listing(app, user_id: str, container_id: str) -> list:
    return app.db.table("research_papers").select(FIELDS).eq("container_id", container_id) \
        .eq("user_id", user_id).order("created_at").execute().data


def owned(app, user_id: str, paper_id: str) -> dict:
    rows = app.db.table("research_papers").select(FIELDS).eq("id", paper_id).eq("user_id", user_id).execute().data
    if not rows:
        raise ApiError("That paper was not found.", 404)
    return rows[0]


def add(app, user_id: str, container_id: str, filename: str, data: bytes) -> dict:
    containers.owned(app, user_id, container_id)
    digest = hashlib.sha256(data).hexdigest()
    mine = app.db.table("research_papers").select("container_id, size, hash, status, id") \
        .eq("user_id", user_id).execute().data
    here = [p for p in mine if p["container_id"] == container_id]
    existing = next((p for p in here if p["hash"] == digest), None)
    if existing:
        raise ApiError("This paper is already in the container.", 409)
    if len(here) >= MAX_PAPERS:
        raise ApiError(f"A container holds up to {MAX_PAPERS} papers.")
    if sum(p["size"] for p in mine) + len(data) > MAX_USER_BYTES:
        raise ApiError("Your research storage is full. Remove some papers first.")

    pages, meta = read_pages(data)
    row = app.db.table("research_papers").insert({
        "container_id": container_id, "user_id": user_id, "filename": filename, "hash": digest,
        "title": guess_title(meta["title"], pages[0], filename), "authors": meta["author"][:300],
        "page_count": len(pages), "size": len(data),
    }).execute().data[0]
    try:
        app.db.table("research_pages").insert([
            {"paper_id": row["id"], "page_number": number, "content": text}
            for number, text in enumerate(pages, 1) if text
        ]).execute()
        storage.keep(app, user_id, row["id"], data)
    except Exception:
        # A half-saved paper would block uploading it again.
        app.db.table("research_papers").delete().eq("id", row["id"]).execute()
        raise
    containers.touch(app, container_id)
    return owned(app, user_id, row["id"])


def delete(app, user_id: str, paper_id: str) -> None:
    paper = owned(app, user_id, paper_id)
    storage.forget(app, user_id, [paper_id])
    app.db.table("research_papers").delete().eq("id", paper_id).eq("user_id", user_id).execute()
    containers.touch(app, paper["container_id"])


def link(app, user_id: str, paper_id: str) -> str:
    owned(app, user_id, paper_id)
    return storage.link(app, user_id, paper_id)
