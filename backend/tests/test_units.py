from datetime import date

import pytest

from recallo.config import ConfigError, Settings
from recallo.errors import ApiError
from recallo.services import documents, emails, exams, reviews, topics
from recallo.services.pdf import split_text

DAY = date(2026, 1, 1)


def test_review_intervals_grow_while_the_student_passes():
    reps, ease, interval, seen = 0, 2.5, 0, []
    for _ in range(5):
        plan = reviews.schedule(10, reps, ease, interval, on=DAY)
        reps, ease, interval = plan.repetitions, plan.ease, plan.interval_days
        seen.append(interval)
    assert seen[:2] == [1, 6]
    assert seen == sorted(seen) and seen[-1] > 30


def test_failing_resets_the_interval_and_never_drops_below_one_day():
    plan = reviews.schedule(0, repetitions=4, ease=1.3, interval_days=60, on=DAY)
    assert (plan.interval_days, plan.repetitions, plan.mastered, plan.ease) == (1, 0, False, 1.3)


def test_one_pass_mark():
    assert not reviews.schedule(7, on=DAY).mastered
    assert reviews.schedule(8, on=DAY).mastered


def test_only_well_formed_questions_are_kept_and_answers_survive_shuffling():
    good = {"question": "Q?", "options": {"A": "right", "B": "b", "C": "c", "D": "d"}, "answer": "a"}
    bad = [{"question": "", "options": good["options"], "answer": "A"},
           {"question": "Q", "options": ["1", "2"], "answer": "A"},
           {"question": "Q", "options": good["options"], "answer": "E"},
           {"question": "Q", "options": good["options"], "answer": ""}, "nonsense"]
    parsed = exams.parse_questions({"questions": [good, *bad]})
    assert len(parsed) == 1
    assert parsed[0]["options"][parsed[0]["answer"]] == "right"


def test_grading_counts_missing_and_invalid_answers_as_wrong():
    questions = {q: {"answer": "A", "options": {"A": "x", "B": "y"}} for q in "123"}
    rows = exams.grade(["1", "2", "3"], questions, {"1": "A", "2": "Z"})
    assert [r["is_correct"] for r in rows] == [True, False, False]
    assert rows[1]["selected_answer"] is None


def test_split_text_keeps_everything_within_the_size():
    text = "word " * 1000
    pieces = split_text(text, 300, 50)
    assert all(len(p) <= 300 for p in pieces)
    assert sum(p.count("word") for p in pieces) >= 1000


def test_grouping_handles_one_piece_and_caps_the_number_of_topics():
    assert topics.group_pieces(["only"], [[1.0]]) == ["only"]
    pieces = [f"p{i}" for i in range(40)]
    vectors = [[float(i == j) for j in range(40)] for i in range(40)]
    groups = topics.group_pieces(pieces, vectors)
    assert len(groups) <= topics.MAX_TOPICS
    assert "\n".join(groups).split("\n") == pieces


def test_requests_for_summaries_and_questions_are_recognised():
    assert documents.SUMMARY.search("Please summarise this file")
    assert documents.QUESTIONS.search("can you make some questions from this document")
    assert not documents.QUESTIONS.search("what is a cell?")
    assert not documents.SUMMARY.search("what is a cell?")


def test_email_escapes_user_text():
    _, html = emails.exam_result("<b>Eve</b>", "<script>x</script>", 9, 1, 10, DAY, "http://app")
    assert "<script>" not in html and "<b>Eve" not in html


def test_missing_settings_are_named():
    try:
        Settings.from_env({"SUPABASE_URL": "x"})
    except ConfigError as error:
        assert "GROQ_API_KEY" in str(error) and ".env.example" in str(error)
    else:
        raise AssertionError("expected ConfigError")


def test_unreadable_ai_json_is_asked_for_again(monkeypatch):
    from recallo.services import ai
    from recallo.services.catalog import CatalogStore
    from recallo.services.usage import Meter

    class Reply:
        headers: dict = {}

        def __init__(self, status, body):
            self.status_code, self.ok, self.body = status, status == 200, body

        def json(self):
            return self.body

    bad = Reply(400, {"error": {"code": "json_validate_failed"}})
    good = Reply(200, {"choices": [{"message": {"content": '{"a": 1}'}}]})
    replies = [bad, good]
    monkeypatch.setattr(ai.requests, "post", lambda *args, **kwargs: replies.pop(0))
    model = ai.ChatModel(CatalogStore(Settings("http://db", "k", "k", "k")), Meter())
    assert model.ask_json("system", "prompt", feature="exams") == {"a": 1}
    replies[:] = [bad] * 3
    with pytest.raises(ApiError) as error:
        model.ask_json("system", "prompt", feature="exams")
    assert error.value.status == 502 and not replies


def test_a_rejected_api_key_is_not_reported_as_busy(monkeypatch):
    from recallo.errors import ApiError
    from recallo.services import ai

    class Rejected:
        ok, status_code, headers = False, 401, {}

        def json(self):
            return {"error": {"message": "Invalid API Key"}}

    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: Rejected())
    with pytest.raises(ApiError) as error:
        ai._post("http://x", {}, {})
    assert "API key" in error.value.message


def test_a_wrong_page_number_is_replaced_by_the_page_that_holds_the_finding():
    from recallo.services.research.notes import find_page

    chunk = [(1, "Introduction to adaptive quizzes in online courses."),
             (3, "Limitations: the study covered a single university course over eight weeks.")]
    assert find_page("The study covered a single university course.", chunk) == 3
    assert find_page("Entirely unrelated statement about volcanoes erupting.", chunk) is None
