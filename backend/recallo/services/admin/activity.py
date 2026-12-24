"""The activity log. Rows can be added but never changed."""


def record(app, actor: dict, area: str, action: str, target: str = "", ok: bool = True) -> None:
    app.db.table("admin_activity").insert({
        "actor_id": actor["user_id"], "actor_name": actor["name"], "actor_email": actor["email"],
        "area": area, "action": action, "target": target[:200], "ok": ok}).execute()


def recent(app, *, area: str = "", search: str = "", page: int = 1, size: int = 30) -> dict:
    query = app.db.table("admin_activity").select("*", count="exact")
    if area:
        query = query.eq("area", area)
    # PostgREST reads these characters as part of the filter.
    words = "".join(c for c in search if c not in '%,()*\\":').strip()
    if words:
        query = query.or_(",".join(f"{column}.ilike.*{words}*" for column in
                                   ("actor_name", "actor_email", "action", "target")))
    start = (page - 1) * size
    result = query.order("id", desc=True).range(start, start + size - 1).execute()
    return {"items": result.data, "total": result.count}
