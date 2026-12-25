import io
import zipfile

import pytest
import requests

from recallo.errors import ApiError
from recallo.services.convert import split_markdown, to_markdown
from pdf_factory import make_pdf


def docx(*paragraphs) -> bytes:
    """A minimal Word file. Each paragraph is (style, text)."""
    body = "".join(
        f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>'
        if style else f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        for style, text in paragraphs)
    xml = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
           f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return out.getvalue()


def test_pdf_repeated_headers_and_page_numbers_are_removed():
    pages = ["Course Notes Header\nStacks are LIFO structures used for undo.\n1",
             "Course Notes Header\nQueues are FIFO structures used for printing.\n2",
             "Course Notes Header\nTrees store items in levels.\n3"]
    text = to_markdown("lecture.pdf", make_pdf(*pages))
    assert text.startswith("# lecture\n")
    assert "Course Notes Header" not in text and "\n1\n" not in text
    assert "Stacks are LIFO structures used for undo." in text


def test_wrapped_lines_join_and_headings_and_bullets_are_marked():
    raw = ("Binary Search Trees\n"
           "A binary search tree keeps smaller keys on the left and larger keys on the\n"
           "right of every node, which makes lookup fast.\n"
           "Key Facts\n"
           "• Insertion is O(log n) on average\n"
           "• Deletion has three cases\n")
    text = to_markdown("notes.txt", raw.encode())
    assert "## Binary Search Trees" in text or "### Binary Search Trees" in text
    assert "on the right of every node" in text
    assert "- Insertion is O(log n) on average\n- Deletion has three cases" in text


def test_word_headings_and_lists_survive():
    data = docx(("Heading1", "Sorting"), (None, "Sorting puts items in order."), ("Heading2", "Merge sort"),
                ("ListParagraph", "Divide the list"))
    text = to_markdown("sorting.docx", data)
    assert "## Sorting" in text and "### Merge sort" in text
    assert "Sorting puts items in order." in text


def test_markdown_is_kept_and_unsupported_types_are_refused():
    assert "## Plan\n\n- Read chapter 1" in to_markdown("plan.md", b"## Plan\n\n- Read chapter 1")
    with pytest.raises(ApiError):
        to_markdown("slides.pptx", b"x")
    with pytest.raises(ApiError):
        to_markdown("empty.txt", b"   \n  ")


def test_sections_are_split_at_headings():
    text = "# Title\n\n## One\n" + "a " * 300 + "\n\n## Two\n" + "b " * 300
    pieces = split_markdown(text, 700)
    assert pieces[0].startswith("# Title") and any(p.startswith("## Two") for p in pieces)
    assert all(len(p) <= 700 for p in pieces)


def test_uploads_of_any_supported_type_are_accepted(client, alice):
    for name, data in [("notes.txt", b"Photosynthesis turns light into sugar in leaves."),
                       ("notes.docx", docx((None, "Photosynthesis turns light into sugar in leaves.")))]:
        reply = client.post("/api/documents", headers=alice.headers,
                            data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")
        assert reply.status_code == 201, reply.json
    reply = client.post("/api/documents", headers=alice.headers,
                        data={"file": (io.BytesIO(b"x"), "slides.pptx")}, content_type="multipart/form-data")
    assert reply.status_code == 400


def test_the_markdown_copy_can_be_opened(client, alice):
    upload = client.post("/api/documents", headers=alice.headers,
                         data={"file": (io.BytesIO(b"Mitochondria make energy."), "biology.txt")},
                         content_type="multipart/form-data")
    assert upload.status_code == 201, upload.json
    link = client.get(f"/api/files/{upload.json['id']}/link?format=md", headers=alice.headers)
    assert link.status_code == 200 and "/object/sign/" in link.json["url"]
    stored = requests.get(link.json["url"], timeout=10)
    assert stored.status_code == 200 and stored.text.startswith("# biology\n")
    assert "Mitochondria make energy." in stored.text
