import io
from pathlib import Path

import pytest

import routes.file_routes as file_routes


@pytest.fixture(params=["/upload", "/quiz-question"])
def upload(request, client, monkeypatch):
    """Post a file to each upload route and record what the processor received."""
    seen = {}

    def record(path, file_name):
        seen.update(path=Path(path), name=file_name, existed=Path(path).exists())
        if seen.get("fail"):
            raise RuntimeError("processing failed")

    def process_pdf(path, _db, _key, _user, _hash, file_name):
        record(path, file_name)
        return True, 1, file_name, "file-id"

    def process_pdf_for_quiz(path, _key, _user, _db, _hash, file_name):
        record(path, file_name)
        return {"status": "success"}

    monkeypatch.setattr(file_routes, "process_pdf", process_pdf)
    monkeypatch.setattr(file_routes, "process_pdf_for_quiz", process_pdf_for_quiz)

    def send(filename):
        return client.post(
            request.param,
            data={"user_id": "u1", "file": (io.BytesIO(b"%PDF-"), filename)},
        )

    return send, seen


@pytest.mark.parametrize(
    "filename, shown",
    [
        ("my_notes.pdf", "my_notes.pdf"),
        ("../../evil.pdf", "evil.pdf"),
        ("..\\..\\evil.pdf", "evil.pdf"),
        ("/etc/evil.pdf", "evil.pdf"),
    ],
)
def test_upload_stays_in_folder_and_is_deleted(upload, tmp_path, filename, shown):
    send, seen = upload

    assert send(filename).status_code == 200
    assert seen["path"].parent == tmp_path / "uploads"
    assert seen["existed"]
    assert seen["name"] == shown
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_upload_is_deleted_when_processing_fails(upload, client, tmp_path):
    send, seen = upload
    seen["fail"] = True
    client.application.config["PROPAGATE_EXCEPTIONS"] = False

    assert send("notes.pdf").status_code == 500
    assert list((tmp_path / "uploads").iterdir()) == []
