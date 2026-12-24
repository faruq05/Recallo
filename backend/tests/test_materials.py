from dataclasses import replace

import fake_ai
from recallo import create_app
from test_study import make_topics


def ask(client, person, topic_id):
    return client.post(f"/api/topics/{topic_id}/materials", headers=person.headers if person else {})


def test_without_a_key_topics_get_search_links(client, alice):
    topic = make_topics(client, alice)[0]
    reply = ask(client, alice, topic["topic_id"])
    assert reply.status_code == 200, reply.json
    assert reply.json["videos"] == [] and len(reply.json["searches"]) == 3
    assert all(s["url"].startswith("https://www.youtube.com/results?search_query=") for s in reply.json["searches"])


def test_videos_are_found_once_and_again_after_a_rename(settings, ai_url, alice):
    client = create_app(replace(settings, youtube_api_key="key", youtube_base_url=ai_url)).test_client()
    topic_id = make_topics(client, alice)[0]["topic_id"]
    before = len(fake_ai.requests_seen)
    first = ask(client, alice, topic_id).json
    assert first["videos"][0] == {"id": "video1abcde", "title": "Lesson 1 & more", "channel": "Sample channel"}
    assert ask(client, alice, topic_id).json == first
    assert len(fake_ai.requests_seen) == before + 1
    alice.db.table("topics").update({"title": "Cell biology"}).eq("topic_id", topic_id).execute()
    ask(client, alice, topic_id)
    assert fake_ai.requests_seen[-1]["q"] == ["Cell biology explained"]


def test_a_spent_quota_still_gives_links(settings, ai_url, alice):
    client = create_app(replace(settings, youtube_api_key="spent", youtube_base_url=ai_url)).test_client()
    topic_id = make_topics(client, alice)[0]["topic_id"]
    reply = ask(client, alice, topic_id)
    assert reply.status_code == 200 and reply.json["videos"] == [] and reply.json["searches"]


def test_materials_are_private(client, alice, bob):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    assert ask(client, None, topic_id).status_code == 401
    assert ask(client, bob, topic_id).status_code == 404
