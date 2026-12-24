"""What a signed-in browser can do directly against the database."""
import pytest
from postgrest.exceptions import APIError

from test_study import make_topics, sit_exam


def test_users_see_and_change_only_their_own_rows(client, app, alice, bob):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    sit_exam(client, app, alice, topic_id, correct=5)
    todo = alice.db.table("todos").insert({"title": "Revise"}).execute().data[0]
    assert todo["user_id"] == alice.id

    for table in ("topics", "todos", "quiz_attempts", "user_topic_review_features"):
        assert alice.db.table(table).select("*").execute().data, table
        assert bob.db.table(table).select("*").execute().data == [], table

    assert bob.db.table("topics").update({"title": "hacked"}).eq("topic_id", topic_id).execute().data == []
    assert bob.db.table("topics").delete().eq("topic_id", topic_id).execute().data == []
    assert bob.db.table("todos").delete().eq("id", todo["id"]).execute().data == []
    with pytest.raises(APIError):
        bob.db.table("todos").insert({"title": "planted", "user_id": alice.id}).execute()

    assert alice.db.table("topics").update({"title": "Mine"}).eq("topic_id", topic_id).execute().data


@pytest.mark.parametrize("table", ["quiz_questions", "exams", "document_chunks", "chat_logs", "ai_usage", "files",
                                   "admin_members", "ai_providers", "ai_keys", "ai_models", "ai_routes", "app_settings",
                                   "student_accounts", "ai_requests", "admin_activity"])
def test_private_tables_are_closed_to_browsers(alice, table):
    with pytest.raises(APIError):
        alice.db.table(table).select("*").execute()


def test_browsers_cannot_change_scores_or_status(client, app, alice):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    sit_exam(client, app, alice, topic_id, correct=2)
    for table, values in (("quiz_attempts", {"score": 10}), ("user_topic_review_features", {"mastered": True}),
                          ("topics", {"topic_status": "Completed"})):
        with pytest.raises(APIError):
            alice.db.table(table).update(values).eq("user_id", alice.id).execute()
    with pytest.raises(APIError):
        alice.db.rpc("consume_ai_quota", {"p_subject": "x", "p_cost": 1, "p_limit": 9}).execute()


@pytest.mark.parametrize("name, values", [
    ("ai_catalog", {}), ("ai_load", {}), ("admin_students", {}), ("admin_student_counts", {}),
    ("admin_provider_health", {}), ("admin_usage_days", {"p_days": 3}),
    ("admin_usage_split", {"p_since": "2026-01-01"}), ("admin_end_sessions", {"p_user": "00000000-0000-0000-0000-000000000000"}),
    ("use_ai_allowance", {"p_subject": "x", "p_cost": -50, "p_daily": 9, "p_monthly": None}),
    ("record_ai_request", {"p_row": {}})])
def test_admin_functions_are_closed_to_browsers(alice, name, values):
    with pytest.raises(APIError) as error:
        alice.db.rpc(name, values).execute()
    assert error.value.code == "42501"
