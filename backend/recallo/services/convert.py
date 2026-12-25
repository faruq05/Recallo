"""Turns an uploaded file into clean Markdown. No AI is used here.

The Markdown is what gets saved, split into sections and sent to the AI. Repeated page headers and
footers, page numbers and line breaks in the middle of sentences are removed first, so the AI reads
less text and each section starts at a real heading.
"""
import io
import re
import zipfile
from collections import Counter
from xml.etree import ElementTree

from pypdf import PdfReader

from ..errors import ApiError
from .pdf import split_text

MAX_PAGES = 150
MAX_CHARS = 200_000
UPLOAD_TYPES = (".pdf", ".docx", ".txt", ".md")
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

BULLET = re.compile(r"^\s*(?:[•●▪◦·]|[-*])\s+(.+)$")
NUMBERED = re.compile(r"^\s*\d{1,3}[.)]\s+(.+)$")
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+(\S.*)$")
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)
SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "vs", "with"}
ENDS_SENTENCE = (".", "!", "?", ":", ";", ")", '"', "”")
SENTENCE_END = (".", "!", "?", ":")


def to_markdown(name: str, data: bytes) -> str:
    """Return the file's text as Markdown, titled with the file name."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        body = _pdf_body(data)
    elif lower.endswith(".docx"):
        body = _docx_body(data)
    elif lower.endswith(".md"):
        body = _text(data).strip()
    elif lower.endswith(".txt"):
        body = _lines_to_markdown(_text(data).splitlines())
    else:
        raise ApiError("Only PDF, Word, text and Markdown files are supported.")
    if not body.strip():
        raise ApiError("No text was found in that file. Scanned pages are not supported.")
    text = f"# {_title(name)}\n\n{body}".strip() + "\n"
    if len(text) > MAX_CHARS:
        raise ApiError("That file has too much text. Please upload a shorter one.")
    return text


def _title(name: str) -> str:
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return re.sub(r"\s+", " ", stem.replace("_", " ")).strip()[:120] or "Document"


def _text(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


def _pdf_body(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PAGES:
            raise ApiError(f"That PDF has more than {MAX_PAGES} pages. Please upload a shorter one.")
        pages = [(page.extract_text() or "").replace("\x00", "").splitlines() for page in reader.pages]
    except ApiError:
        raise
    except Exception as error:
        raise ApiError("That PDF could not be read. It may be damaged or password protected.") from error
    return _lines_to_markdown(_drop_furniture(pages))


def _drop_furniture(pages: list) -> list:
    """Remove page numbers, and headers or footers that repeat on most pages."""
    cleaned = [[line.strip() for line in lines] for lines in pages]
    if len(cleaned) >= 3:
        counts = Counter(line for lines in cleaned for line in set(lines) if line and len(line) <= 100)
        repeated = {line for line, n in counts.items() if n >= max(3, len(cleaned) // 2)}
    else:
        repeated = set()
    lines = []
    for page in cleaned:
        lines.extend(line for line in page if line not in repeated and not PAGE_NUMBER.match(line))
        lines.append("")
    return lines


def _is_heading(line: str) -> tuple:
    """Return (level, text) for a line that looks like a heading, or (0, '')."""
    if not line or len(line) > 80 or line.endswith(ENDS_SENTENCE + (",",)):
        return 0, ""
    match = SECTION_NUMBER.match(line)
    if match and not line[len(match.group(1)):].strip()[:1].islower():
        depth = match.group(1).count(".") + 1
        return min(depth, 3) + 1, line
    words = line.split()
    if line.isupper() and len(words) <= 10 and sum(c.isalpha() for c in line) >= 4:
        return 2, line.title()
    if len(words) <= 8 and all(w[0].isupper() or w.lower() in SMALL_WORDS for w in words if w[0].isalpha()) \
            and sum(w[0].isupper() for w in words) >= 2:
        return 3, line
    return 0, ""


def _lines_to_markdown(lines: list) -> str:
    """Join wrapped lines into paragraphs, keep bullets, and mark headings."""
    blocks: list = []    # each block is a paragraph, a heading or a run of bullets
    current = None       # the paragraph or bullet being built
    kind = ""
    for raw in lines:
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            if current is not None:
                blocks.append(current)
            current, kind = None, ""
            continue
        level, heading = _is_heading(line)
        bullet = BULLET.match(line) or NUMBERED.match(line)
        if level:
            if level == 3 and not any(block.startswith("#") for block in blocks):
                level = 2  # the first title-cased line of a document is its main heading
            if current is not None:
                blocks.append(current)
            blocks.append(f"{'#' * level} {heading}")
            current, kind = None, ""
        elif bullet:
            if current is not None and kind != "item":
                blocks.append(current)
                current = None
            if current is None:
                current = ""
            current = f"{current}\n- {bullet.group(1)}" if current else f"- {bullet.group(1)}"
            kind = "item"
        elif current is None:
            current, kind = line, "text"
        elif kind == "item" and not line[:1].islower():
            blocks.append(current)
            current, kind = line, "text"
        elif kind == "text" and current.endswith(SENTENCE_END) and line[:1].isupper():
            # Paper PDFs often leave no gap between paragraphs, so a capital after a full stop starts one.
            blocks.append(current)
            current, kind = line, "text"
        elif current.endswith("-") and line[:1].islower():
            current = current[:-1] + line  # a word split across two lines
        else:
            current += " " + line
    if current is not None:
        blocks.append(current)
    return "\n\n".join(blocks)


def _docx_body(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except Exception as error:
        raise ApiError("That Word file could not be read. Please save it again as .docx.") from error
    blocks = []
    for para in root.iter(f"{WORD}p"):
        text = "".join(node.text or "" for node in para.iter(f"{WORD}t")).strip()
        if not text:
            continue
        style = para.find(f"{WORD}pPr/{WORD}pStyle")
        name = (style.get(f"{WORD}val") if style is not None else "") or ""
        if name == "Title":
            blocks.append(f"# {text}")
        elif re.fullmatch(r"Heading\d", name):
            blocks.append(f"{'#' * min(int(name[-1]) + 1, 4)} {text}")
        elif para.find(f"{WORD}pPr/{WORD}numPr") is not None:
            blocks.append(f"- {text}")
        else:
            blocks.append(text)
    return "\n\n".join(blocks)


def split_markdown(text: str, size: int, overlap: int = 0) -> list:
    """Split at headings where possible, so each piece is a whole section. Long sections are cut further."""
    sections, current = [], ""
    for block in re.split(r"\n(?=#{1,4} )", text):
        if current and len(current) + len(block) > size:
            sections.append(current)
            current = block
        else:
            current = f"{current}\n{block}" if current else block
    if current:
        sections.append(current)
    pieces = []
    for section in sections:
        pieces.extend([section] if len(section) <= size else split_text(section, size, overlap))
    return [piece.strip() for piece in pieces if piece.strip()]
