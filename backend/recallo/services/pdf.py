"""PDF text extraction and splitting."""
import io
import logging

from pypdf import PdfReader

from ..errors import ApiError

log = logging.getLogger(__name__)
MAX_PAGES = 150
MAX_CHARS = 200_000


def extract_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PAGES:
            raise ApiError(f"That PDF has more than {MAX_PAGES} pages. Please upload a shorter one.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ApiError:
        raise
    except Exception as error:
        log.info("Unreadable PDF: %s", type(error).__name__)
        raise ApiError("That PDF could not be read. It may be damaged or password protected.") from error
    text = text.replace("\x00", "").strip()
    if not text:
        raise ApiError("No text was found in that PDF. Scanned pages are not supported.")
    if len(text) > MAX_CHARS:
        raise ApiError("That PDF has too much text. Please upload a shorter one.")
    return text


def split_text(text: str, size: int, overlap: int = 0) -> list:
    """Split into pieces of at most `size` characters, breaking at natural boundaries."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for mark in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(mark, start + size // 2, end)
                if cut != -1:
                    end = cut + len(mark)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces
