"""Research containers. Every query is filtered by the signed-in user."""
from datetime import datetime, timezone

from ...errors import ApiError
from . import storage

MAX_CONTAINERS = 30
LIMITS = {"name": 120, "subject": 200, "description": 2000, "field": 120, "keywords": 300}
REQUIRED = ("name", "subject", "description")
ICONS = ("flask", "microscope", "brain", "shield", "heart", "cpu", "book", "globe", "atom", "graduation")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(data: dict) -> dict:
    row = {}
    for key, limit in LIMITS.items():
        value = str(data.get(key) or "").strip()
        if key in REQUIRED and not value:
            raise ApiError(f"Please fill in the container {key}.")
        row[key] = value[:limit]
    row["icon"] = data.get("icon") if data.get("icon") in ICONS else "flask"
    return row


def owned(app, user_id: str, container_id: str) -> dict:
    rows = app.db.table("research_containers").select("*").eq("id", container_id) \
        .eq("user_id", user_id).execute().data
    if not rows:
        raise ApiError("That research container was not found.", 404)
    return rows[0]


def touch(app, container_id: str) -> None:
    app.db.table("research_containers").update({"updated_at": now()}).eq("id", container_id).execute()


def listing(app, user_id: str) -> list:
    rows = app.db.table("research_containers") \
        .select("*, research_papers(count), research_reports(count)") \
        .eq("user_id", user_id).order("updated_at", desc=True).execute().data
    for row in rows:
        for key, table in (("paper_count", "research_papers"), ("report_count", "research_reports")):
            counted = row.pop(table, None)
            row[key] = counted[0]["count"] if counted else 0
    return rows


def create(app, user_id: str, data: dict) -> dict:
    row = clean(data)
    held = app.db.table("research_containers").select("id", count="exact").eq("user_id", user_id).execute()
    if (held.count or 0) >= MAX_CONTAINERS:
        raise ApiError(f"You can have up to {MAX_CONTAINERS} research containers. Delete one first.")
    return app.db.table("research_containers").insert({**row, "user_id": user_id}).execute().data[0]


def update(app, user_id: str, container_id: str, data: dict) -> dict:
    current = owned(app, user_id, container_id)
    row = clean({**current, **data})
    return app.db.table("research_containers").update({**row, "updated_at": now()}) \
        .eq("id", container_id).eq("user_id", user_id).execute().data[0]


def delete(app, user_id: str, container_id: str) -> None:
    owned(app, user_id, container_id)
    papers = app.db.table("research_papers").select("id").eq("container_id", container_id).execute().data
    storage.forget(app, user_id, [p["id"] for p in papers])
    app.db.table("research_containers").delete().eq("id", container_id).eq("user_id", user_id).execute()
