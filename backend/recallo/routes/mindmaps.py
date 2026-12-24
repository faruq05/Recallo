"""Making mind maps. The browser reads and manages saved maps through Supabase."""
from flask import Blueprint, g, jsonify

from ..auth import login_required
from ..errors import ApiError
from ..services import mindmaps
from ..services.limits import use_ai
from ..web import as_uuid, json_body, services

bp = Blueprint("mindmaps", __name__, url_prefix="/api")


@bp.post("/mindmaps")
@login_required
def create_mind_map():
    body = json_body()
    prompt = str(body.get("prompt") or "").strip()
    file_id = as_uuid(body["file_id"], "document") if body.get("file_id") else None
    if not prompt and not file_id:
        raise ApiError("Say what you want to study, or choose a PDF.")
    if len(prompt) > mindmaps.MAX_PROMPT:
        raise ApiError(f"Please keep the request under {mindmaps.MAX_PROMPT} characters.")
    use_ai(g.user, feature="mindmaps")
    return jsonify(mindmaps.create_mind_map(services(), g.user.id, prompt, file_id)), 201
