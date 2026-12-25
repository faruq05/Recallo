"""The PDF Library page."""
from flask import Blueprint, g, jsonify, request

from ..auth import login_required
from ..errors import ApiError
from ..services import library
from ..web import json_body, services

bp = Blueprint("library", __name__, url_prefix="/api/files")


@bp.get("")
@login_required
def list_files():
    return jsonify(library.list_files(services(), g.user.id))


@bp.get("/<uuid:file_id>/link")
@login_required
def file_link(file_id):
    fmt = "md" if request.args.get("format") == "md" else "pdf"
    return jsonify({"url": library.link(services(), g.user.id, str(file_id), fmt)})


@bp.put("/<uuid:file_id>")
@login_required
def rename_file(file_id):
    name = str(json_body().get("name") or "").strip()
    if not name:
        raise ApiError("A name is required.")
    library.rename(services(), g.user.id, str(file_id), name[:200])
    return jsonify({"name": name[:200]})


@bp.delete("/<uuid:file_id>")
@login_required
def delete_file(file_id):
    library.delete(services(), g.user.id, str(file_id))
    return jsonify({"message": "File deleted."})
