"""Topics, exams, progress, flashcards and reviews. Signed-in users only."""
from flask import Blueprint, g, jsonify, request

from ..auth import login_required
from ..errors import ApiError
from ..services import exams, history, materials, reviews, topics
from ..services.limits import use_ai
from ..web import as_uuid, json_body, read_upload, services

bp = Blueprint("study", __name__, url_prefix="/api")


@bp.post("/topics")
@login_required
def create_topics():
    name, data = read_upload()
    use_ai(g.user, feature="topics", cost=2)
    count = topics.create_topics(services(), g.user.id, name, data)
    return jsonify({"message": f"Created {count} topic{'s' if count != 1 else ''} from {name}.",
                    "count": count}), 201


@bp.post("/topics/<uuid:topic_id>/materials")
@login_required
def study_materials(topic_id):
    return jsonify(materials.study_materials(services(), g.user, str(topic_id)))


@bp.post("/reviews/refresh")
@login_required
def refresh_reviews():
    return jsonify({"updated_count": reviews.flag_overdue(services(), g.user.id)})


@bp.get("/exams/open")
@login_required
def open_exam():
    topic_id = as_uuid(request.args.get("topic_id"), "topic")
    return jsonify({"exam": exams.open_exam(services(), g.user.id, topic_id)})


@bp.post("/exams")
@login_required
def start_exam():
    topic_id = as_uuid(json_body().get("topic_id"), "topic")
    difficulty = json_body().get("difficulty") or exams.DEFAULT_DIFFICULTY
    if not isinstance(difficulty, str) or difficulty not in exams.DIFFICULTIES:
        raise ApiError("Choose easy, medium or hard.")
    app = services()
    if not exams.open_exam(app, g.user.id, topic_id):
        exams.owned_topic(app, g.user.id, topic_id)
        use_ai(g.user, feature="exams")
    return jsonify(exams.start_exam(app, g.user.id, topic_id, difficulty))


@bp.post("/exams/<uuid:exam_id>/submit")
@login_required
def submit_exam(exam_id):
    answers = json_body().get("answers")
    if not isinstance(answers, dict):
        raise ApiError("Answers are required.")
    return jsonify(exams.submit_exam(services(), g.user, str(exam_id), answers))


@bp.get("/progress")
@login_required
def get_progress():
    return jsonify(history.progress(services(), g.user.id))


@bp.get("/attempts/<uuid:attempt_id>/analysis")
@login_required
def answer_analysis(attempt_id):
    return jsonify(history.analysis(services(), g.user.id, str(attempt_id)))


@bp.post("/attempts/<uuid:attempt_id>/flashcards")
@login_required
def flashcards(attempt_id):
    app = services()
    history.owned_attempt(app, g.user.id, str(attempt_id))
    cards = history.saved_flashcards(app, g.user.id, str(attempt_id))
    if not cards:
        use_ai(g.user, feature="flashcards")
        cards = history.make_flashcards(app, g.user.id, str(attempt_id))
    return jsonify({"flashcards": cards})
