"""Students: what they use, what they may use, and suspending an account."""
from ...errors import ApiError
from ..catalog import FEATURES, STUDENT_FEATURES
from . import activity, checks
from .members import FOREVER, _auth, sign_out

SIZE = 25


def _public(row: dict, rules) -> dict:
    premium = row["plan"] == "premium"
    daily, monthly = (rules.premium_daily, rules.premium_monthly) if premium else (rules.free_daily, rules.free_monthly)
    return {**{k: v for k, v in row.items() if k != "total"}, "cost": float(row["cost"]),
            "allowed_today": daily if row["daily_limit"] is None else row["daily_limit"],
            "allowed_month": monthly if row["monthly_limit"] is None else row["monthly_limit"]}


def search(app, *, text: str = "", only: str = "", sort: str = "newest", page: int = 1) -> dict:
    rows = app.db.rpc("admin_students", {
        "p_search": text[:100], "p_filter": only if only in ("free", "premium", "suspended") else "",
        "p_sort": sort if sort == "usage" else "newest", "p_limit": SIZE, "p_offset": (page - 1) * SIZE}).execute().data
    rules = app.catalog.get().settings
    return {"students": [_public(row, rules) for row in rows], "total": rows[0]["total"] if rows else 0, "size": SIZE,
            "counts": app.db.rpc("admin_student_counts", {}).execute().data[0],
            "plans": {"free": {"daily": rules.free_daily, "monthly": rules.free_monthly},
                      "premium": {"daily": rules.premium_daily, "monthly": rules.premium_monthly}}}


def _student(app, user_id: str) -> dict:
    rows = app.db.rpc("admin_students", {"p_user": user_id, "p_limit": 1}).execute().data
    if not rows:
        raise ApiError("That student no longer exists.", 404)
    return rows[0]


def detail(app, user_id: str) -> dict:
    row = _student(app, user_id)
    days = app.db.rpc("admin_usage_days", {"p_days": 30, "p_user": user_id}).execute().data
    split = app.db.rpc("admin_usage_split", {"p_since": days[0]["day"], "p_user": user_id}).execute().data
    by_feature = {}
    for item in split:
        label = FEATURES[item["feature"]].label if item["feature"] in FEATURES else "Reading documents"
        by_feature[label] = by_feature.get(label, 0) + item["requests"]
    return {**_public(row, app.catalog.get().settings), "days": days,
            "by_feature": sorted(({"label": k, "requests": v} for k, v in by_feature.items()), key=lambda f: -f["requests"]),
            "all_features": [{"key": key, "label": FEATURES[key].label} for key in STUDENT_FEATURES]}


def change(app, actor: dict, user_id: str, body: dict) -> dict:
    row = _student(app, user_id)
    values, done = {}, []
    who = row["email"] or row["name"] or user_id
    if "plan" in body and body["plan"] != row["plan"]:
        if body["plan"] not in ("free", "premium"):
            raise ApiError("Choose the free or premium plan.")
        values["plan"] = body["plan"]
        done.append(f"Moved a student to the {body['plan']} plan")
    for key, label in (("daily_limit", "Daily limit"), ("monthly_limit", "Monthly limit")):
        if key in body:
            value = checks.number(body[key], label, high=1_000_000)
            if value != row[key]:
                values[key] = value
                done.append(f"Set a student's {label.lower()} to {value if value is not None else 'the plan default'}")
    if "disabled_features" in body:
        off = checks.choices(body["disabled_features"], STUDENT_FEATURES, "features")
        if set(off) != set(row["disabled_features"]):
            values["disabled_features"] = off
            done.append("Changed a student's features. Off: " + (", ".join(FEATURES[k].label for k in off) or "none"))
    if "suspended" in body and checks.flag(body, "suspended", "Suspended") != row["suspended"]:
        values["suspended"] = body["suspended"]
        done.append("Suspended a student" if body["suspended"] else "Reactivated a student")
    if values:
        app.db.table("student_accounts").upsert({"user_id": user_id, **values, "updated_at": "now"}).execute()
        app.accounts.forget(user_id)
        if "suspended" in values:
            _auth(app.db.auth.admin.update_user_by_id, user_id, {"ban_duration": FOREVER if values["suspended"] else "none"})
            if values["suspended"]:
                sign_out(app, user_id)
        for action in done:
            activity.record(app, actor, "students", action, who)
    return detail(app, user_id)
