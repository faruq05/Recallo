import requests

from conftest import STUDY_PAGES, pdf_form
from test_study import make_topics


def files(client, person):
    return client.get("/api/files", headers=person.headers).json


def test_uploads_are_kept_listed_and_opened(client, alice):
    client.post("/api/documents", data=pdf_form("Cells divide by mitosis. " * 50, name="chat.pdf"),
                headers=alice.headers)
    make_topics(client, alice)
    listed = {f["kind"]: f for f in files(client, alice)}
    assert listed["chat"]["name"] == "chat.pdf" and listed["chat"]["topic_count"] == 0
    assert listed["study"]["topic_count"] > 0 and all(f["size"] > 0 for f in listed.values())

    url = client.get(f"/api/files/{listed['chat']['id']}/link", headers=alice.headers).json["url"]
    fetched = requests.get(url, timeout=10)
    assert fetched.status_code == 200 and fetched.content.startswith(b"%PDF")


def test_rename_and_delete_carry_over_to_topics(client, alice):
    make_topics(client, alice)
    file_id = files(client, alice)[0]["id"]
    assert client.put(f"/api/files/{file_id}", json={"name": "Biology"}, headers=alice.headers).status_code == 200
    assert {t["file_name"] for t in alice.db.table("topics").select("file_name").execute().data} == {"Biology"}
    url = client.get(f"/api/files/{file_id}/link", headers=alice.headers).json["url"]

    assert client.delete(f"/api/files/{file_id}", headers=alice.headers).status_code == 200
    assert files(client, alice) == [] and alice.db.table("topics").select("*").execute().data == []
    assert requests.get(url, timeout=10).status_code >= 400
    # The same PDF can be uploaded again.
    assert client.post("/api/topics", data=pdf_form(*STUDY_PAGES), headers=alice.headers).status_code == 201


def test_files_are_private(client, alice, bob):
    make_topics(client, alice)
    file_id = files(client, alice)[0]["id"]
    assert client.get("/api/files").status_code == 401
    assert files(client, bob) == []
    for response in (client.get(f"/api/files/{file_id}/link", headers=bob.headers),
                     client.put(f"/api/files/{file_id}", json={"name": "x"}, headers=bob.headers),
                     client.delete(f"/api/files/{file_id}", headers=bob.headers)):
        assert response.status_code == 404
    assert alice.db.storage.from_("pdfs").list(alice.id) == []
