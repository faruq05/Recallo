import fake_ai
import pytest
from conftest import pdf_form
from postgrest.exceptions import APIError

PROFILE = {"role": "Third year CSE student", "instructions": "Answer with Kotlin examples.", "tone": "direct"}


def save(client, person, **body):
    return client.put("/api/personalisation", json=body, headers=person.headers)


def asked_since(before):
    """Everything the AI was told since then, as one string."""
    return " ".join(m["content"] for r in fake_ai.requests_seen[before:] for m in r.get("messages", []))


def chat(client, person=None, **body):
    before = len(fake_ai.requests_seen)
    reply = client.post("/api/chat", json={"message": "Explain recursion", **body},
                        headers=person.headers if person else {})
    assert reply.status_code == 200, reply.json
    return asked_since(before)


def test_saved_context_reaches_the_ai_for_its_owner_only(client, alice, bob):
    assert save(client, alice, profile=PROFILE).status_code == 200
    seen = chat(client, alice)
    assert "Third year CSE student" in seen and "Kotlin examples" in seen and "no praise or filler" in seen
    assert "Kotlin" not in chat(client, bob)
    assert "Kotlin" not in chat(client)


def test_it_applies_to_documents_and_mind_maps(client, alice):
    save(client, alice, profile=PROFILE)
    client.post("/api/documents", data=pdf_form("Recursion calls itself. " * 40), headers=alice.headers)
    for message in ("What is recursion?", "Summarise this file", "Make questions from this document"):
        assert "Kotlin examples" in chat(client, alice, message=message, mode="document"), message
    before = len(fake_ai.requests_seen)
    reply = client.post("/api/mindmaps", json={"prompt": "Learn recursion"}, headers=alice.headers)
    assert reply.status_code == 201, reply.json
    assert "Kotlin examples" in asked_since(before)


def test_turning_it_off_keeps_the_text_but_sends_nothing(client, alice):
    save(client, alice, profile=PROFILE)
    assert save(client, alice, enabled=False).json["profile"]["role"] == PROFILE["role"]
    assert "Kotlin" not in chat(client, alice)
    assert client.get("/api/personalisation", headers=alice.headers).json["enabled"] is False


def test_bad_values_are_refused_and_it_is_private(client, alice):
    assert save(client, alice, profile={"role": "x" * 201}).status_code == 400
    assert save(client, alice, profile={"tone": "rude"}).status_code == 400
    assert save(client, alice, profile={"goals": 5}).status_code == 400
    assert save(client, alice, enabled="yes").status_code == 400
    assert client.get("/api/personalisation").status_code == 401
    save(client, alice, profile=PROFILE)
    with pytest.raises(APIError):
        alice.db.table("personalisation").select("*").execute()
