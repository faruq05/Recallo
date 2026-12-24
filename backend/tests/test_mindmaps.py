import pytest
from postgrest.exceptions import APIError

import fake_ai
from conftest import pdf_form
from recallo.errors import ApiError
from recallo.services.mindmaps import MATERIAL_CHARS, MAX_NODES, build_branches, pick_material


def make_map(client, person, **body):
    return client.post("/api/mindmaps", json=body, headers=person.headers if person else {})


def test_a_prompt_makes_a_saved_map(client, alice):
    reply = make_map(client, alice, prompt="Plan three days of biology")
    assert reply.status_code == 201, reply.json
    assert reply.json["step_count"] == 12 and len(reply.json["branches"]) == 4
    assert reply.json["partial"] is False and "user_id" not in reply.json
    saved = alice.db.table("mind_maps").select("*").execute().data
    assert [m["map_id"] for m in saved] == [reply.json["map_id"]]
    assert saved[0]["prompt"] == "Plan three days of biology" and saved[0]["done_steps"] == []


def test_a_pdf_can_be_used_with_or_without_a_prompt(client, alice, bob):
    pages = ["Mitochondria produce energy for the cell through respiration. " * 40]
    file_id = client.post("/api/documents", data=pdf_form(*pages), headers=alice.headers).json["id"]
    reply = make_map(client, alice, file_id=file_id)
    assert reply.status_code == 201 and reply.json["file_name"] == "notes.pdf"
    assert "Mitochondria produce energy" in fake_ai.requests_seen[-1]["messages"][-1]["content"]
    assert make_map(client, alice, file_id=file_id, prompt="Only the basics").status_code == 201
    # Someone else's document cannot be used.
    assert make_map(client, bob, file_id=file_id).status_code in (400, 404)


def test_bad_requests_are_refused(client, alice):
    assert make_map(client, None, prompt="Biology").status_code == 401
    assert make_map(client, alice).status_code == 400
    assert make_map(client, alice, prompt="x" * 2001).status_code == 400
    assert make_map(client, alice, file_id="nonsense").status_code == 400


def test_maps_are_private_and_only_progress_and_title_can_change(client, alice, bob):
    map_id = make_map(client, alice, prompt="Biology").json["map_id"]
    mine, theirs = alice.db.table("mind_maps"), bob.db.table("mind_maps")
    assert theirs.select("*").execute().data == []
    assert bob.db.table("mind_maps").update({"title": "hacked"}).eq("map_id", map_id).execute().data == []
    assert bob.db.table("mind_maps").delete().eq("map_id", map_id).execute().data == []

    changed = mine.update({"title": "Cells", "done_steps": [2, 4]}).eq("map_id", map_id).execute().data[0]
    assert changed["title"] == "Cells" and changed["done_steps"] == [2, 4]
    with pytest.raises(APIError):
        alice.db.table("mind_maps").update({"branches": []}).eq("map_id", map_id).execute()
    with pytest.raises(APIError):
        alice.db.table("mind_maps").insert({"title": "x", "branches": [], "step_count": 1}).execute()
    assert alice.db.table("mind_maps").delete().eq("map_id", map_id).execute().data


def test_messy_ai_replies_are_cleaned():
    levels = [(1, "a"), (2, "b"), (9, "c"), (7, "d"), ("x", "e"), (3, "f")]
    raw = [{"level": level, "title": title, "minutes": 10} for level, title in levels]
    branches, steps = build_branches(
        ["junk", {"title": " "}, *raw, {"level": 0, "title": "g", "note": 5, "minutes": "soon"}])
    a, e, g = branches
    assert [n["title"] for n in a["children"][0]["children"]] == ["c", "d"]
    assert [n["title"] for n in e["children"]] == ["f"]
    assert "minutes" not in a and e["children"][0]["minutes"] == 10
    assert g == {"id": 7, "title": "g", "note": "", "children": []}
    assert steps == 4
    many, steps = build_branches([{"level": 1, "title": "x"}] * 500)
    assert len(many) == steps == MAX_NODES
    for bad in (None, "text", [], [{"level": 1, "title": "only one"}]):
        with pytest.raises(ApiError):
            build_branches(bad)


def test_long_documents_are_sampled_from_start_to_end():
    text = "\n".join(f"Paragraph {i} talks about subject {i}." for i in range(5000))
    material, partial = pick_material(text)
    assert partial and len(material) < MATERIAL_CHARS * 1.1
    assert "Paragraph 0 " in material and "Paragraph 4999 " in material
    assert pick_material("short") == ("short", False)


def ask(client, person, **body):
    return client.post("/api/chat", json=body, headers=person.headers if person else {})


def test_asking_about_a_box_tells_the_ai_which_one(client, alice):
    saved = make_map(client, alice, prompt="Plan biology").json
    idea = saved["branches"][1]["children"][1]
    first = ask(client, alice, message="Explain this", map_id=saved["map_id"], node_id=idea["id"])
    assert first.status_code == 200, first.json
    system = fake_ai.requests_seen[-1]["messages"][0]["content"]
    assert "Selected box: Sample study plan > Part 2 > Idea 2.2" in system
    assert "Learn about Idea 2.2." in system and "Plan biology" in system
    assert "Boxes under it: Detail 2.2.1; Detail 2.2.2" in system and "Boxes beside it: Idea 2.1" in system
    # The chat is saved under the box's name and can be continued.
    assert first.json["title"] == "Idea 2.2"
    again = ask(client, alice, message="More", map_id=saved["map_id"], node_id=idea["id"],
                conversation_id=first.json["conversation_id"])
    assert "(turn 2)" in again.json["response"]
    assert "Selected box" in fake_ai.requests_seen[-1]["messages"][0]["content"]

    whole = ask(client, alice, message="Where do I start?", map_id=saved["map_id"], node_id=0)
    assert whole.json["title"] == "Sample study plan"


def test_asking_about_a_box_needs_your_own_map(client, alice, bob):
    map_id = make_map(client, alice, prompt="Biology").json["map_id"]
    assert ask(client, None, message="hi", map_id=map_id, node_id=1).status_code == 401
    assert ask(client, bob, message="hi", map_id=map_id, node_id=1).status_code == 404
    assert ask(client, alice, message="hi", map_id=map_id, node_id=999).status_code == 404
    for node_id in (None, "1", True):
        assert ask(client, alice, message="hi", map_id=map_id, node_id=node_id).status_code == 400
    assert ask(client, alice, message="hi", map_id="nonsense", node_id=1).status_code == 400
