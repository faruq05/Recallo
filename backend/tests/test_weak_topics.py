def test_overdue_topics_become_weak_without_changing_scores(client, supabase):
    supabase.tables = {
        "user_topic_review_features": [
            {"user_id": "u1", "topic_id": "late", "next_review_date": "2020-01-01"},
            {"user_id": "u1", "topic_id": "later", "next_review_date": "2020-01-02"},
            {"user_id": "u1", "topic_id": "future", "next_review_date": "2999-01-01"},
        ],
        "topics": [
            {"user_id": "u1", "topic_id": t, "topic_status": "Completed"}
            for t in ("late", "later", "future")
        ],
        "quiz_attempts": [
            {"user_id": "u1", "topic_id": t, "attempt_id": t, "score": 9}
            for t in ("late", "later", "future")
        ],
    }

    response = client.post("/api/update-weak-topics", json={"user_id": "u1"})

    assert response.status_code == 200
    assert response.get_json()["updated_count"] == 2
    statuses = {t["topic_id"]: t["topic_status"] for t in supabase.tables["topics"]}
    assert statuses == {"late": "Weak", "later": "Weak", "future": "Completed"}
    assert [a["score"] for a in supabase.tables["quiz_attempts"]] == [9, 9, 9]
