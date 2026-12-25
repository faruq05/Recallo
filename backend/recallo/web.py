"""Small helpers shared by the routes."""
import uuid

from flask import current_app, request

from .errors import ApiError
from .services.convert import UPLOAD_TYPES


def services():
    return current_app.extensions["recallo"]


def json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("Expected a JSON body.")
    return data


def as_uuid(value, what: str = "ID") -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError) as error:
        raise ApiError(f"Invalid {what}.") from error


def read_upload(limit: int | None = None) -> tuple:
    """Return (display name, bytes) for an uploaded PDF, Word, text or Markdown file."""
    file = request.files.get("file")
    if not file or not file.filename:
        raise ApiError("Choose a file to upload.")
    name = file.filename.replace("\\", "/").rsplit("/", 1)[-1].strip()[:200]
    if not name.lower().endswith(UPLOAD_TYPES):
        raise ApiError("Only PDF, Word, text and Markdown files are supported.")
    limit = limit or services().settings.max_upload_bytes
    data = file.read(limit + 1)
    if len(data) > limit:
        raise ApiError(f"That file is too large. The limit is {limit // (1024 * 1024)} MB.", 413)
    if name.lower().endswith(".pdf") and not data.startswith(b"%PDF"):
        raise ApiError("That file does not look like a PDF.")
    if name.lower().endswith(".docx") and not data.startswith(b"PK"):
        raise ApiError("That file does not look like a Word document.")
    return name, data


def read_pdf_upload(limit: int | None = None) -> tuple:
    """Return (display name, bytes) for the uploaded PDF. Nothing touches the disk."""
    file = request.files.get("file")
    if not file or not file.filename:
        raise ApiError("Choose a PDF file to upload.")
    name = file.filename.replace("\\", "/").rsplit("/", 1)[-1].strip()[:200]
    if not name.lower().endswith(".pdf"):
        raise ApiError("Only PDF files are supported.")
    limit = limit or services().settings.max_upload_bytes
    data = file.read(limit + 1)
    if len(data) > limit:
        raise ApiError(f"That file is too large. The limit is {limit // (1024 * 1024)} MB.", 413)
    if not data.startswith(b"%PDF"):
        raise ApiError("That file does not look like a PDF.")
    return name, data
