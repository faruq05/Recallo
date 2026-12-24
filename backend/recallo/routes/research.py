"""The Research Workspace API. Everything is private to the signed-in user."""
import io
import re

from flask import Blueprint, g, jsonify, request, send_file

from ..auth import login_required
from ..errors import ApiError
from ..services.limits import use_ai
from ..services.research import containers, export, papers, reports
from ..web import as_uuid, json_body, read_pdf_upload, services

bp = Blueprint("research", __name__, url_prefix="/api/research")

FORMATS = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv": "text/csv",
}


@bp.get("/containers")
@login_required
def list_containers():
    return jsonify(containers.listing(services(), g.user.id))


@bp.post("/containers")
@login_required
def create_container():
    return jsonify(containers.create(services(), g.user.id, json_body())), 201


@bp.get("/containers/<uuid:container_id>")
@login_required
def open_container(container_id):
    app, user, ident = services(), g.user.id, str(container_id)
    return jsonify({
        "container": containers.owned(app, user, ident),
        "papers": papers.listing(app, user, ident),
        "reports": reports.listing(app, user, ident),
        "saved_topics": reports.saved_topics(app, user, ident),
    })


@bp.put("/containers/<uuid:container_id>")
@login_required
def update_container(container_id):
    return jsonify(containers.update(services(), g.user.id, str(container_id), json_body()))


@bp.delete("/containers/<uuid:container_id>")
@login_required
def delete_container(container_id):
    containers.delete(services(), g.user.id, str(container_id))
    return jsonify({"message": "Container deleted."})


@bp.post("/containers/<uuid:container_id>/papers")
@login_required
def upload_paper(container_id):
    # Papers with figures are often bigger than the limit for other uploads.
    request.max_content_length = papers.MAX_BYTES + 64 * 1024
    name, data = read_pdf_upload(papers.MAX_BYTES)
    return jsonify(papers.add(services(), g.user.id, str(container_id), name, data)), 201


@bp.get("/papers/<uuid:paper_id>/link")
@login_required
def paper_link(paper_id):
    return jsonify({"url": papers.link(services(), g.user.id, str(paper_id))})


@bp.delete("/papers/<uuid:paper_id>")
@login_required
def delete_paper(paper_id):
    papers.delete(services(), g.user.id, str(paper_id))
    return jsonify({"message": "Paper removed."})


@bp.post("/containers/<uuid:container_id>/reports")
@login_required
def create_report(container_id):
    body = json_body()
    ids = body.get("paper_ids")
    if not isinstance(ids, list):
        raise ApiError("Choose the papers to use.")
    options = body.get("options") if isinstance(body.get("options"), dict) else {}
    ids = [as_uuid(i, "paper ID") for i in ids]
    return jsonify(reports.create(services(), g.user.id, str(container_id), str(body.get("kind")), ids, options)), 201


@bp.get("/reports/<uuid:report_id>")
@login_required
def open_report(report_id):
    return jsonify(reports.get(services(), g.user.id, str(report_id)))


@bp.post("/reports/<uuid:report_id>/step")
@login_required
def run_step(report_id):
    app = services()
    report = reports.pending(app, g.user.id, str(report_id))
    if reports.next_step_needs_ai(report):
        use_ai(g.user, feature="research")
    return jsonify(reports.step(app, g.user.id, report))


@bp.put("/reports/<uuid:report_id>")
@login_required
def edit_report(report_id):
    body = json_body()
    return jsonify(reports.edit(services(), g.user.id, str(report_id), body.get("title"), body.get("content")))


@bp.post("/reports/<uuid:report_id>/columns")
@login_required
def add_column(report_id):
    name = str(json_body().get("name") or "")
    use_ai(g.user, feature="research")
    return jsonify(reports.add_column(services(), g.user.id, str(report_id), name))


@bp.post("/reports/<uuid:report_id>/sections/<key>")
@login_required
def regenerate_section(report_id, key):
    instruction = str(json_body().get("instruction") or "")
    use_ai(g.user, feature="research")
    return jsonify(reports.regenerate_section(services(), g.user.id, str(report_id), key, instruction))


@bp.post("/reports/<uuid:report_id>/regenerate")
@login_required
def regenerate(report_id):
    return jsonify(reports.regenerate(services(), g.user.id, str(report_id))), 201


@bp.delete("/reports/<uuid:report_id>")
@login_required
def delete_report(report_id):
    reports.delete(services(), g.user.id, str(report_id))
    return jsonify({"message": "Report deleted."})


@bp.get("/reports/<uuid:report_id>/export/<kind>")
@login_required
def export_report(report_id, kind):
    app = services()
    report = reports.get(app, g.user.id, str(report_id))
    if kind not in FORMATS or report["status"] != "ready":
        raise ApiError("That download is not available.", 404)
    if kind != "docx" and report["kind"] != "matrix":
        raise ApiError("Spreadsheet downloads are for the literature matrix.")
    if kind == "docx":
        container = containers.owned(app, g.user.id, report["container_id"])
        data = export.docx(report, container["name"])
    else:
        data = export.csv_file(report) if kind == "csv" else export.xlsx(report)
    name = re.sub(r"[^\w\- ]+", "", report["title"]).strip() or "report"
    return send_file(io.BytesIO(data), mimetype=FORMATS[kind], as_attachment=True, download_name=f"{name}.{kind}")


@bp.post("/reports/<uuid:report_id>/topics/<section_id>")
@login_required
def save_topic(report_id, section_id):
    return jsonify(reports.save_topic(services(), g.user.id, str(report_id), section_id)), 201


@bp.delete("/topics/<uuid:topic_id>")
@login_required
def remove_topic(topic_id):
    reports.remove_topic(services(), g.user.id, str(topic_id))
    return jsonify({"message": "Topic removed."})
