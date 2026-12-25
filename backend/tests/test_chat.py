from conftest import pdf_form


def chat(client, person=None, **body):
    return client.post("/api/chat", json=body, headers=person.headers if person else {})


def test_signed_out_visitors_can_chat_and_nothing_is_stored(client):
    first = chat(client, message="What is a cell?")
    assert first.status_code == 200 and first.json["conversation_id"] is None
    history = [{"role": "user", "content": "What is a cell?"}, {"role": "assistant", "content": "A unit."}]
    second = chat(client, message="Give an example", history=history)
    assert "(turn 2)" in second.json["response"]


def test_signed_out_visitors_cannot_use_private_features(client):
    assert chat(client, message="hi", mode="document").status_code == 401
    for path in ("/api/conversations", "/api/progress", "/api/documents", "/api/settings"):
        assert client.get(path).status_code == 401, path
    assert client.get("/api/progress", headers={"Authorization": "Bearer forged"}).status_code == 401


def test_memory_belongs_to_one_conversation(client, alice, bob):
    first = chat(client, alice, message="My secret code word is pineapple").json
    follow_up = chat(client, alice, message="Again?", conversation_id=first["conversation_id"]).json
    assert "(turn 2)" in follow_up["response"]
    # Bob starts fresh, with none of Alice's turns.
    assert "(turn 1)" in chat(client, bob, message="Hello").json["response"]
    stolen = chat(client, bob, message="What was said?", conversation_id=first["conversation_id"])
    assert stolen.status_code == 404


def test_another_user_cannot_read_rename_or_delete_a_conversation(client, alice, bob):
    conversation = chat(client, alice, message="Hello there").json["conversation_id"]
    base = f"/api/conversations/{conversation}"
    assert client.get(base + "/logs", headers=bob.headers).status_code == 404
    assert client.put(base, json={"title": "mine"}, headers=bob.headers).status_code == 404
    assert client.delete(base, headers=bob.headers).status_code == 404
    assert client.get("/api/conversations", headers=bob.headers).json == []

    assert client.put(base, json={"title": "Biology"}, headers=alice.headers).status_code == 200
    assert client.get("/api/conversations", headers=alice.headers).json[0]["title"] == "Biology"
    assert len(client.get(base + "/logs", headers=alice.headers).json) == 1
    assert client.delete(base, headers=alice.headers).status_code == 200


def test_document_chat_uses_only_the_owners_documents(client, alice, bob):
    pages = ["Mitochondria produce energy for the cell through respiration. " * 40]
    upload = client.post("/api/documents", data=pdf_form(*pages), headers=alice.headers)
    assert upload.status_code == 201, upload.json
    assert upload.json["chunks"] > 1
    assert client.post("/api/documents", data=pdf_form(*pages), headers=alice.headers).status_code == 409

    for message in ("What do mitochondria produce?", "Summarise this file", "Make questions from this document"):
        reply = chat(client, alice, message=message, mode="document")
        assert reply.status_code == 200, (message, reply.json)

    assert "could not find" in chat(client, bob, message="mitochondria?", mode="document").json["response"]
    assert chat(client, bob, message="Summarise this file", mode="document").status_code == 400
    other = chat(client, bob, message="Summarise this file", mode="document", file_id=upload.json["id"])
    assert other.status_code in (400, 404)


def test_bad_uploads_are_refused(client, alice):
    cases = [
        (pdf_form(name="slides.pptx", data=b"hello"), 400),
        (pdf_form(name="fake.pdf", data=b"hello"), 400),
        (pdf_form(name="broken.pdf", data=b"%PDF-1.4 nothing"), 400),
        (pdf_form(name="big.pdf", data=b"%PDF" + b"0" * (5 * 1024 * 1024)), 413),
        ({}, 400),
    ]
    for form, status in cases:
        response = client.post("/api/documents", data=form, headers=alice.headers)
        assert response.status_code == status, (response.json, status)
        assert response.json["error"]


def test_daily_limit(settings):
    from dataclasses import replace

    from recallo import create_app

    client = create_app(replace(settings, daily_limit_anonymous=2)).test_client()
    address = {"REMOTE_ADDR": "198.51.100." + str(__import__("random").randint(1, 250))}
    client_app_db = client.application.extensions["recallo"].db
    client_app_db.table("ai_usage").delete().eq("subject", f"ip:{address['REMOTE_ADDR']}").execute()
    codes = [client.post("/api/chat", json={"message": "hi"}, environ_base=address).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
