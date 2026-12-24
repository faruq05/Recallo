from dataclasses import replace

import fake_ai
from recallo import create_app
from recallo.services.materials import excerpt
from test_study import make_topics


def ask(client, person, topic_id):
    return client.post(f"/api/topics/{topic_id}/materials", headers=person.headers if person else {})


def searches(since):
    return [r for r in fake_ai.requests_seen[since:] if "q" in r]


def test_without_a_key_concepts_get_search_links(client, alice):
    topic = make_topics(client, alice)[0]
    reply = ask(client, alice, topic["topic_id"])
    assert reply.status_code == 200, reply.json
    assert reply.json["videos_enabled"] is False
    first = reply.json["concepts"][0]
    assert first["name"] == f"{topic['title']} basics"[:80] and first["videos"] == []
    assert first["search_url"].startswith("https://www.youtube.com/results?search_query=")


def test_videos_are_ranked_found_once_and_again_after_a_rename(settings, ai_url, alice):
    client = create_app(replace(settings, youtube_api_key="key", youtube_base_url=ai_url)).test_client()
    topics = make_topics(client, alice)
    topic_id = topics[0]["topic_id"]
    before = len(fake_ai.requests_seen)
    first = ask(client, alice, topic_id).json
    assert len(searches(before)) == len(first["concepts"]) == 2
    videos = first["concepts"][0]["videos"]
    # The short clip is left out, and equally relevant videos are ordered by popularity.
    assert len(videos) == 3 and [v["views"] for v in videos] == sorted((v["views"] for v in videos), reverse=True)
    assert videos[0]["views"] == 40_000 and videos[0]["likes"] == 1600 and videos[0]["seconds"] == 3723
    assert "&amp;" not in videos[0]["title"] and videos[0]["why"] and "description" not in videos[0]
    assert ask(client, alice, topic_id).json == first
    assert len(searches(before)) == 2

    # The other topic of the same PDF was analysed by the same AI request.
    analysed = len([r for r in fake_ai.requests_seen if "messages" in r])
    ask(client, alice, topics[1]["topic_id"])
    assert len([r for r in fake_ai.requests_seen if "messages" in r]) == analysed

    alice.db.table("topics").update({"title": "Cell biology"}).eq("topic_id", topic_id).execute()
    renamed = ask(client, alice, topic_id).json
    assert renamed["concepts"][0]["name"] == "Cell biology basics"


def test_a_spent_quota_still_gives_links(settings, ai_url, alice):
    client = create_app(replace(settings, youtube_api_key="spent", youtube_base_url=ai_url)).test_client()
    topic_id = make_topics(client, alice)[0]["topic_id"]
    reply = ask(client, alice, topic_id)
    assert reply.status_code == 200 and reply.json["concepts"][0]["videos"] == []
    assert reply.json["concepts"][0]["search_url"]


def test_long_sections_keep_their_headings_and_ending():
    text = "Linked Lists\n" + "filler words here. " * 500 + "\nHeap Sort\n" + "more filler text. " * 500 + "THE END."
    short = excerpt(text, 3000)
    assert len(short) < 3300 and "Linked Lists" in short and "Heap Sort" in short and "THE END." in short


def test_materials_are_private(client, alice, bob):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    assert ask(client, None, topic_id).status_code == 401
    assert ask(client, bob, topic_id).status_code == 404
