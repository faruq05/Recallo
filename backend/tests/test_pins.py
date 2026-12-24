from test_chat import chat


def test_a_message_can_be_pinned_listed_and_removed(client, alice):
    reply = chat(client, alice, message="Explain osmosis").json
    assert reply["message_id"]
    made = client.post("/api/pins", json={"message_id": reply["message_id"], "role": "ai", "text": " Sample answer "},
                       headers=alice.headers)
    assert made.status_code == 201, made.json
    pin = client.get("/api/pins", headers=alice.headers).json[0]
    assert pin["text"] == "Sample answer" and pin["conversation_id"] == reply["conversation_id"]
    assert pin["title"] and pin["message_id"] == reply["message_id"]
    logs = client.get(f"/api/conversations/{reply['conversation_id']}/logs", headers=alice.headers).json
    assert logs[0]["message_id"] == reply["message_id"]

    client.delete(f"/api/pins/{pin['pin_id']}", headers=alice.headers)
    assert client.get("/api/pins", headers=alice.headers).json == []


def test_pins_are_private_and_go_with_their_chat(client, alice, bob):
    reply = chat(client, alice, message="Explain diffusion").json
    body = {"message_id": reply["message_id"], "role": "user", "text": "diffusion"}
    assert client.post("/api/pins", json=body).status_code == 401
    assert client.post("/api/pins", json=body, headers=bob.headers).status_code == 404
    for bad in ({**body, "text": ""}, {**body, "text": "x" * 2001}, {**body, "role": "system"},
                {**body, "message_id": "nonsense"}):
        assert client.post("/api/pins", json=bad, headers=alice.headers).status_code == 400, bad
    pin = client.post("/api/pins", json=body, headers=alice.headers).json["pin_id"]
    client.delete(f"/api/pins/{pin}", headers=bob.headers)
    assert client.get("/api/pins", headers=bob.headers).json == []
    assert len(client.get("/api/pins", headers=alice.headers).json) == 1
    client.delete(f"/api/conversations/{reply['conversation_id']}", headers=alice.headers)
    assert client.get("/api/pins", headers=alice.headers).json == []
