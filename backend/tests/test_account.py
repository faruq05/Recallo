"""Deleting a student's profile: the password is checked on the server, and nothing is removed without it."""
from test_study import make_topics, sit_exam

PASSWORD = "test-password-123"


def _exists(services, table, user_id):
    return bool(services.db.table(table).select("*").eq("user_id", user_id).execute().data)


def test_delete_needs_a_password(client, alice):
    assert client.post("/api/account/delete", json={}, headers=alice.headers).status_code == 400
    assert client.post("/api/account/delete", json={"password": 12}, headers=alice.headers).status_code == 400
    assert client.post("/api/account/delete", json={"password": ""}, headers=alice.headers).status_code == 400


def test_wrong_password_deletes_nothing(client, app, alice):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    response = client.post("/api/account/delete", json={"password": "not-the-password"}, headers=alice.headers)
    assert response.status_code == 403
    assert "not right" in response.get_json()["error"]

    services = app.extensions["recallo"]
    assert _exists(services, "users", alice.id)
    assert services.db.table("topics").select("topic_id").eq("topic_id", topic_id).execute().data
    assert client.get("/api/settings", headers=alice.headers).status_code == 200


def test_right_password_deletes_the_profile_and_its_data(client, app, alice):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    sit_exam(client, app, alice, topic_id, correct=7)
    services = app.extensions["recallo"]
    assert _exists(services, "users", alice.id)

    response = client.post("/api/account/delete", json={"password": PASSWORD}, headers=alice.headers)
    assert response.status_code == 200
    assert response.get_json() == {"deleted": True}

    assert not _exists(services, "users", alice.id)
    assert not services.db.table("topics").select("topic_id").eq("topic_id", topic_id).execute().data
    assert not services.db.table("quiz_attempts").select("attempt_id").eq("user_id", alice.id).execute().data
    assert client.get("/api/settings", headers=alice.headers).status_code == 401


def test_a_deleted_login_cannot_delete_again(client, alice):
    assert client.post("/api/account/delete", json={"password": PASSWORD}, headers=alice.headers).status_code == 200
    assert client.post("/api/account/delete", json={"password": PASSWORD}, headers=alice.headers).status_code == 401
