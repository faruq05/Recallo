import fake_ai
from conftest import STUDY_PAGES, pdf_form


def make_topics(client, person):
    response = client.post("/api/topics", data=pdf_form(*STUDY_PAGES), headers=person.headers)
    assert response.status_code == 201, response.json
    return person.db.table("topics").select("*").execute().data


def sit_exam(client, app, person, topic_id, correct):
    """Start an exam and answer the first `correct` questions rightly."""
    exam = client.post("/api/exams", json={"topic_id": topic_id}, headers=person.headers)
    assert exam.status_code == 200, exam.json
    db = app.extensions["recallo"].db
    answers = {}
    for i, question in enumerate(exam.json["questions"]):
        right = db.table("quiz_questions").select("answer").eq("question_id", question["question_id"]) \
            .execute().data[0]["answer"]
        answers[question["question_id"]] = right if i < correct else next(x for x in "ABCD" if x != right)
    response = client.post(f"/api/exams/{exam.json['exam_id']}/submit", json={"answers": answers},
                           headers=person.headers)
    return exam.json, response


def test_upload_makes_topics_once(client, alice):
    topics = make_topics(client, alice)
    assert topics and all(t["file_name"] == "notes.pdf" for t in topics)
    again = client.post("/api/topics", data=pdf_form(*STUDY_PAGES), headers=alice.headers)
    assert again.status_code == 409


def test_a_short_pdf_makes_one_topic(client, alice):
    response = client.post("/api/topics", data=pdf_form("Cells are small."), headers=alice.headers)
    assert response.status_code == 201 and response.json["count"] == 1


def test_exam_flow_from_start_to_review(client, app, alice, bob):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    started = client.post("/api/exams", json={"topic_id": topic_id}, headers=alice.headers).json
    assert len(started["questions"]) == 10
    assert all(set(q) == {"question_id", "question_text", "options"} for q in started["questions"])
    # A refresh gets the same exam back.
    assert client.get(f"/api/exams/open?topic_id={topic_id}", headers=alice.headers).json["exam"]["exam_id"] \
        == started["exam_id"]
    assert client.post("/api/exams", json={"topic_id": topic_id}, headers=bob.headers).status_code == 404
    assert client.post(f"/api/exams/{started['exam_id']}/submit", json={"answers": {}},
                       headers=bob.headers).status_code == 404

    exam, result = sit_exam(client, app, alice, topic_id, correct=7)
    assert result.status_code == 200, result.json
    assert (result.json["score"], result.json["mastered"]) == (7, False)
    repeat = client.post(f"/api/exams/{exam['exam_id']}/submit", json={"answers": {}}, headers=alice.headers)
    assert repeat.status_code == 409

    attempt = result.json["attempt_id"]
    analysis = client.get(f"/api/attempts/{attempt}/analysis", headers=alice.headers).json
    assert sum(q["is_correct"] for q in analysis["questions"]) == 7
    assert client.get(f"/api/attempts/{attempt}/analysis", headers=bob.headers).status_code == 404
    cards = client.post(f"/api/attempts/{attempt}/flashcards", headers=alice.headers)
    assert cards.status_code == 200 and cards.json["flashcards"]
    assert client.post(f"/api/attempts/{attempt}/flashcards", headers=alice.headers).json == cards.json
    assert client.post(f"/api/attempts/{attempt}/flashcards", headers=bob.headers).status_code == 404

    # The next exam repeats some mistakes and a pass improves the plan.
    second, result = sit_exam(client, app, alice, topic_id, correct=10)
    missed = {q["question_id"] for q in analysis["questions"] if not q["is_correct"]}
    assert len(missed & {q["question_id"] for q in second["questions"]}) == 3
    assert result.json["mastered"]
    progress = client.get("/api/progress", headers=alice.headers).json
    assert [a["score"] for a in progress["attempts"]] == [7, 10]
    topic = alice.db.table("topics").select("topic_status").eq("topic_id", topic_id).execute().data[0]
    assert topic["topic_status"] == "Completed"


def test_overdue_topics_are_flagged_without_touching_scores(client, app, alice):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    sit_exam(client, app, alice, topic_id, correct=9)
    db = app.extensions["recallo"].db
    db.table("user_topic_review_features").update({"next_review_date": "2020-01-01"}).eq("topic_id", topic_id).execute()
    assert client.post("/api/reviews/refresh", headers=alice.headers).json == {"updated_count": 1}
    assert alice.db.table("quiz_attempts").select("score").execute().data == [{"score": 9}]
    assert alice.db.table("topics").select("topic_status").eq("topic_id", topic_id).execute().data[0][
        "topic_status"] == "Weak"


def test_settings_and_reminders(client, app, alice):
    assert client.get("/api/settings", headers=alice.headers).json["daily_reminders"] is True
    saved = client.put("/api/settings", json={"daily_reminders": False}, headers=alice.headers)
    assert saved.json == {"email_results": True, "daily_reminders": False}
    assert client.get("/api/settings", headers=alice.headers).json["daily_reminders"] is False
    assert client.post("/api/tasks/reminders").status_code == 403
    ok = client.post("/api/tasks/reminders", headers={"Authorization": "Bearer cron-test"})
    assert ok.status_code == 200


def test_reminders_are_sent_once_a_day(client, app, alice):
    from recallo.services import reminders

    sent = []

    class Mail:
        enabled = True

        def send(self, to, subject, html):
            sent.append(to)
            return True

        def send_later(self, *args):
            pass

    services = app.extensions["recallo"]
    services.mailer = Mail()
    topic_id = make_topics(client, alice)[0]["topic_id"]
    sit_exam(client, app, alice, topic_id, correct=9)
    services.db.table("user_topic_review_features").update({"next_review_date": "2020-01-01"}) \
        .eq("topic_id", topic_id).execute()
    reminders.send_due_reminders(services)
    reminders.send_due_reminders(services)
    assert sent.count(alice.email) == 1


def test_exam_difficulty_is_chosen_stored_and_repeated_only_at_the_same_level(client, app, alice):
    topic_id = make_topics(client, alice)[0]["topic_id"]
    db = app.extensions["recallo"].db

    def start(level=None):
        body = {"topic_id": topic_id, **({"difficulty": level} if level else {})}
        return client.post("/api/exams", json=body, headers=alice.headers)

    def finish(exam):
        client.post(f"/api/exams/{exam['exam_id']}/submit", json={"answers": {}}, headers=alice.headers)

    def levels(exam):
        ids = [q["question_id"] for q in exam["questions"]]
        return {r["difficulty"] for r in db.table("quiz_questions").select("difficulty")
                .in_("question_id", ids).execute().data}

    assert start("impossible").status_code == 400
    before = len(fake_ai.requests_seen)
    hard = start("hard").json
    assert hard["difficulty"] == "hard" and levels(hard) == {"hard"}
    assert "Write 10 hard questions" in str(fake_ai.requests_seen[before:])
    finish(hard)
    easy = start("easy").json
    assert easy["difficulty"] == "easy" and levels(easy) == {"easy"}
    assert not {q["question_id"] for q in easy["questions"]} & {q["question_id"] for q in hard["questions"]}
    finish(easy)
    assert start().json["difficulty"] == "medium"
