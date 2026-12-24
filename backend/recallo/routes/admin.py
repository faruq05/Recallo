"""The admin panel's API. Any active admin can read. Changes need the matching permission."""
from functools import wraps

from flask import Blueprint, g, jsonify, request

from ..auth import signed_in
from ..errors import ApiError
from ..services.admin import activity, members, providers, reports, students
from ..web import as_uuid, json_body, services

bp = Blueprint("admin", __name__, url_prefix="/api/admin")


def admin(permission: str | None = None, *, master: bool = False, new_password: bool = False):
    """`new_password` marks the few views open to someone who still has to choose their own password."""
    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            user = signed_in()
            if not user:
                raise ApiError("Please sign in to continue.", 401)
            app = services()
            # Read every time, so that a change of role or a deactivation applies at once.
            member = members.find(app, user.id)
            if not member or not member["active"]:
                raise ApiError("This account cannot use the admin panel.", 403)
            if member["must_change_password"] and not new_password:
                raise ApiError("Choose your own password first.", 403)
            if master and member["role"] != "master":
                raise ApiError("Only the Master Admin can do that.", 403)
            if permission and not members.may(member, permission):
                raise ApiError("You do not have permission to change this.", 403)
            members.seen(app, member)
            g.admin = member
            return view(*args, **kwargs)
        return wrapper
    return decorate


def _page() -> int:
    page = request.args.get("page", 1, type=int)
    return min(max(page, 1), 10_000)


DONE = {"ok": True}


# Signing in ---------------------------------------------------------------------------------

@bp.get("/setup")
def setup_state():
    return jsonify({"needed": members.needs_setup(services())})


@bp.post("/setup")
def set_up():
    members.set_up(services(), json_body())
    return jsonify(DONE), 201


@bp.get("/me")
@admin(new_password=True)
def me():
    allowed = {key: members.may(g.admin, key) for key in members.PERMISSIONS}
    return jsonify({**members.public(g.admin), "can": {**allowed, "members": g.admin["role"] == "master"}})


@bp.put("/me")
@admin()
def rename_me():
    return jsonify(members.rename_self(services(), g.admin, json_body()))


@bp.post("/me/password")
@admin(new_password=True)
def my_password():
    members.change_own_password(services(), g.admin, json_body())
    return jsonify(DONE)


# Reports ------------------------------------------------------------------------------------

@bp.get("/overview")
@admin()
def overview():
    return jsonify(reports.overview(services()))


@bp.get("/usage")
@admin()
def usage():
    days = request.args.get("days", 30, type=int)
    return jsonify(reports.usage(services(), days if days in (1, 7, 30, 90) else 30))


@bp.get("/activity")
@admin()
def activity_log():
    return jsonify(activity.recent(services(), area=request.args.get("area", ""), page=_page(),
                                   search=request.args.get("search", "")[:100]))


@bp.get("/limits")
@admin()
def get_limits():
    return jsonify(reports.limits(services()))


@bp.put("/limits")
@admin("limits")
def save_limits():
    return jsonify(reports.save_limits(services(), g.admin, json_body()))


# Providers, keys and models --------------------------------------------------------------------

@bp.get("/providers")
@admin()
def list_providers():
    return jsonify(providers.overview(services()))


@bp.post("/providers")
@admin("keys")
def add_provider():
    return jsonify(providers.add_provider(services(), g.admin, json_body())), 201


@bp.put("/providers/<uuid:provider_id>")
@admin("keys")
def change_provider(provider_id):
    providers.change_provider(services(), g.admin, str(provider_id), json_body())
    return jsonify(DONE)


@bp.delete("/providers/<uuid:provider_id>")
@admin("keys")
def remove_provider(provider_id):
    providers.remove_provider(services(), g.admin, str(provider_id))
    return jsonify(DONE)


@bp.post("/providers/<uuid:provider_id>/test")
@admin("keys")
def test_provider(provider_id):
    return jsonify(providers.test_provider(services(), g.admin, str(provider_id)))


@bp.put("/providers/<uuid:provider_id>/server-key")
@admin("keys")
def use_server_key(provider_id):
    providers.use_server_key(services(), g.admin, str(provider_id), json_body())
    return jsonify(DONE)


@bp.post("/keys")
@admin("keys")
def add_key():
    body = json_body()
    as_uuid(body.get("provider_id"), "provider")
    return jsonify(providers.add_key(services(), g.admin, body)), 201


@bp.put("/keys/<uuid:key_id>")
@admin("keys")
def change_key(key_id):
    providers.change_key(services(), g.admin, str(key_id), json_body())
    return jsonify(DONE)


@bp.delete("/keys/<uuid:key_id>")
@admin("keys")
def remove_key(key_id):
    providers.remove_key(services(), g.admin, str(key_id))
    return jsonify(DONE)


@bp.post("/models")
@admin("models")
def add_model():
    body = json_body()
    as_uuid(body.get("provider_id"), "provider")
    return jsonify(providers.add_model(services(), g.admin, body)), 201


@bp.put("/models/<uuid:model_id>")
@admin("models")
def change_model(model_id):
    providers.change_model(services(), g.admin, str(model_id), json_body())
    return jsonify(DONE)


@bp.delete("/models/<uuid:model_id>")
@admin("models")
def remove_model(model_id):
    providers.remove_model(services(), g.admin, str(model_id))
    return jsonify(DONE)


@bp.post("/models/<uuid:model_id>/test")
@admin("models")
def test_model(model_id):
    return jsonify(providers.test_model(services(), g.admin, str(model_id)))


@bp.put("/routing")
@admin("models")
def save_routing():
    providers.save_routing(services(), g.admin, json_body())
    return jsonify(DONE)


# Students -----------------------------------------------------------------------------------------

@bp.get("/students")
@admin()
def list_students():
    args = request.args
    return jsonify(students.search(services(), text=args.get("search", "").strip(), only=args.get("filter", ""),
                                   sort=args.get("sort", ""), page=_page()))


@bp.get("/students/<uuid:user_id>")
@admin()
def student(user_id):
    return jsonify(students.detail(services(), str(user_id)))


@bp.put("/students/<uuid:user_id>")
@admin("students")
def change_student(user_id):
    return jsonify(students.change(services(), g.admin, str(user_id), json_body()))


# Members ------------------------------------------------------------------------------------------

@bp.get("/members")
@admin()
def list_members():
    return jsonify({"members": members.everyone(services()), "min_password": members.MIN_PASSWORD,
                    "permissions": [{"key": k, "label": v} for k, v in members.PERMISSIONS.items()]})


@bp.post("/members")
@admin(master=True)
def invite():
    return jsonify(members.invite(services(), g.admin, json_body())), 201


@bp.put("/members/<uuid:user_id>")
@admin(master=True)
def change_member(user_id):
    return jsonify(members.change(services(), g.admin, str(user_id), json_body()))


@bp.post("/members/<uuid:user_id>/password")
@admin(master=True)
def reset_password(user_id):
    members.reset_password(services(), g.admin, str(user_id), json_body())
    return jsonify(DONE)


@bp.delete("/members/<uuid:user_id>")
@admin(master=True)
def remove_member(user_id):
    members.remove(services(), g.admin, str(user_id))
    return jsonify(DONE)
