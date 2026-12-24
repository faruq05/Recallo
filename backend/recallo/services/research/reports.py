"""Saved reports. A report is made in small steps the browser asks for one at a time.

Each step is at most one AI request, so progress can be shown, a free-tier rate limit
only means waiting, and nothing is lost if the server sleeps or the tab is closed.
"""
from ...errors import ApiError
from . import containers, features
from . import notes as paper_notes

LIST_FIELDS = "id, container_id, kind, title, status, sources, done_steps, steps, created_at, updated_at"
MAX_REPORTS = 100
MAX_CONTENT = 400_000


def _progress(report: dict) -> dict:
    steps = report.pop("steps", []) or []
    done = report.pop("done_steps", 0)
    total = len(steps)
    label = ""
    if report["status"] != "ready" and done < total:
        label = steps[done]["label"]
    report["progress"] = {"done": min(done, total), "total": total, "label": label}
    return report


def listing(app, user_id: str, container_id: str) -> list:
    rows = app.db.table("research_reports").select(LIST_FIELDS).eq("container_id", container_id) \
        .eq("user_id", user_id).order("created_at", desc=True).limit(200).execute().data
    return [_progress(row) for row in rows]


def _row(app, user_id: str, report_id: str) -> dict:
    rows = app.db.table("research_reports").select("*").eq("id", report_id).eq("user_id", user_id).execute().data
    if not rows:
        raise ApiError("That report was not found.", 404)
    return rows[0]


def get(app, user_id: str, report_id: str) -> dict:
    return _progress(_row(app, user_id, report_id))


def _papers(app, user_id: str, container_id: str, ids: list) -> dict:
    """The chosen papers, only ever from this user's container."""
    rows = app.db.table("research_papers").select("*").eq("container_id", container_id) \
        .eq("user_id", user_id).in_("id", ids or ["00000000-0000-0000-0000-000000000000"]).execute().data
    return {row["id"]: row for row in rows}


def _pages(app, paper_id: str) -> list:
    rows = app.db.table("research_pages").select("page_number, content").eq("paper_id", paper_id) \
        .order("page_number").limit(1000).execute().data
    return [(row["page_number"], row["content"]) for row in rows]


def _source(number: int, paper: dict) -> dict:
    return {"n": number, "paper_id": paper["id"], "title": paper["title"], "filename": paper["filename"],
            "authors": paper["authors"], "year": paper["year"], "page_count": paper["page_count"],
            "partial": bool(paper.get("partial"))}


def create(app, user_id: str, container_id: str, kind: str, paper_ids: list, options: dict) -> dict:
    containers.owned(app, user_id, container_id)
    if kind not in features.KINDS:
        raise ApiError("Unknown research feature.")
    ids = list(dict.fromkeys(paper_ids))
    least = features.MIN_PAPERS.get(kind, 1)
    if len(ids) < least:
        raise ApiError(f"Choose at least {least} paper{'s' if least > 1 else ''}.")
    if len(ids) > features.MAX_PAPERS:
        raise ApiError(f"Choose at most {features.MAX_PAPERS} papers at a time.")
    papers = _papers(app, user_id, container_id, ids)
    if len(papers) != len(ids):
        raise ApiError("Some of those papers are not in this container.", 404)

    sources, steps = [], []
    for number, paper_id in enumerate(ids, 1):
        paper = papers[paper_id]
        chunks, partial = paper_notes.chunks(_pages(app, paper_id))
        paper["partial"] = partial
        for index in range(len(chunks)):
            if str(index) not in paper["notes"]:
                part = f" (part {index + 1} of {len(chunks)})" if len(chunks) > 1 else ""
                steps.append({"type": "notes", "paper_id": paper_id, "chunk": index,
                              "label": f"Reading P{number}: {paper['title'][:80]}{part}"})
        sources.append(_source(number, paper))
    steps.append({"type": "write", "label": f"Writing the {features.KINDS[kind].lower()} report"})

    held = app.db.table("research_reports").select("title, kind").eq("container_id", container_id).execute().data
    if len(held) >= MAX_REPORTS:
        raise ApiError("This container is full of reports. Delete some old ones first.")
    taken = {row["title"] for row in held}
    number = sum(row["kind"] == kind for row in held) + 1
    while f"{features.KINDS[kind]} {number}" in taken:
        number += 1
    clean = {key: str(options.get(key) or "").strip()[:500] for key in features.OPTIONS[kind]}
    report = app.db.table("research_reports").insert({
        "container_id": container_id, "user_id": user_id, "kind": kind,
        "title": f"{features.KINDS[kind]} {number}", "sources": sources,
        "options": {k: v for k, v in clean.items() if v}, "steps": steps,
    }).execute().data[0]
    containers.touch(app, container_id)
    return _progress(report)


def next_step_needs_ai(report: dict) -> bool:
    if report["status"] == "ready":
        return False
    step = report["steps"][report["done_steps"]]
    return step["type"] == "notes" or features.needs_ai_to_write(report["kind"], report["sources"])


def pending(app, user_id: str, report_id: str) -> dict:
    return _row(app, user_id, report_id)


def _source_papers(app, user_id: str, report: dict) -> dict:
    ids = [s["paper_id"] for s in report["sources"]]
    papers = _papers(app, user_id, report["container_id"], ids)
    if len(papers) != len(ids):
        raise ApiError("A paper used by this report has been removed. Start a new report instead.", 409)
    return papers


def _known_gaps(app, report: dict) -> list:
    rows = app.db.table("research_reports").select("content").eq("container_id", report["container_id"]) \
        .eq("kind", "gaps").eq("status", "ready").order("created_at", desc=True).limit(1).execute().data
    if not rows:
        return []
    return [s["title"] for s in rows[0]["content"].get("sections", []) if s.get("badge")][:6]


def step(app, user_id: str, report: dict) -> dict:
    """Do the next step of `report` and return it with its new progress."""
    if report["status"] == "ready":
        return _progress(report)
    container = containers.owned(app, user_id, report["container_id"])
    papers = _source_papers(app, user_id, report)
    current = report["steps"][report["done_steps"]]
    changes = {"done_steps": report["done_steps"] + 1, "updated_at": containers.now()}

    if current["type"] == "notes":
        paper = papers[current["paper_id"]]
        index = current["chunk"]
        if str(index) not in paper["notes"]:
            chunks, _ = paper_notes.chunks(_pages(app, paper["id"]))
            found = paper_notes.extract(app, chunks[index])
            stored = {"notes": {**paper["notes"], str(index): found}}
            if index == 0:
                # What the first pages print is better than the file's own information.
                for key in ("title", "authors", "year"):
                    if found[key]:
                        stored[key] = found[key]
            app.db.table("research_papers").update(stored).eq("id", paper["id"]).eq("user_id", user_id).execute()
    else:
        sources = []
        for source in report["sources"]:
            fresh = _source(source["n"], papers[source["paper_id"]])
            fresh["partial"] = source.get("partial", False)
            sources.append(fresh)
        extra = {}
        if report["kind"] in ("topics", "methodology"):
            extra["known_gaps"] = _known_gaps(app, report)
        content = features.BUILDERS[report["kind"]](app, container, sources, papers, report["options"], **extra)
        changes.update(content=content, sources=sources, status="ready")
        containers.touch(app, report["container_id"])

    app.db.table("research_reports").update(changes).eq("id", report["id"]).eq("user_id", user_id) \
        .eq("done_steps", report["done_steps"]).execute()
    return get(app, user_id, report["id"])


def _text(value, limit: int) -> str:
    if not isinstance(value, str):
        raise ApiError("The edited report is not in the expected shape.")
    return value.replace("\x00", "")[:limit]


def _table(table) -> dict:
    if not isinstance(table, dict) or not isinstance(table.get("columns"), list) \
            or not isinstance(table.get("rows"), list):
        raise ApiError("The edited table is not in the expected shape.")
    columns = [_text(c, 120) for c in table["columns"]]
    if not 1 <= len(columns) <= 20 or len(table["rows"]) > 60:
        raise ApiError("A table can have up to 20 columns and 60 rows.")
    rows = []
    for row in table["rows"]:
        if not isinstance(row, list) or len(row) != len(columns):
            raise ApiError("Every table row needs one cell per column.")
        rows.append([_text(cell, 3000) for cell in row])
    return {"columns": columns, "rows": rows}


def edit(app, user_id: str, report_id: str, title, content) -> dict:
    report = _row(app, user_id, report_id)
    changes = {"updated_at": containers.now()}
    if title is not None:
        title = _text(title, 200).strip()
        if not title:
            raise ApiError("A title is required.")
        changes["title"] = title
    if content is not None:
        if report["status"] != "ready":
            raise ApiError("Wait for the report to finish before editing it.", 409)
        if not isinstance(content, dict) or not isinstance(content.get("sections"), list):
            raise ApiError("The edited report is not in the expected shape.")
        # Only the words and table cells change; labels such as "Speculative" stay as generated.
        original = {s["id"]: s for s in report["content"]["sections"]}
        sections = []
        for item in content["sections"]:
            if not isinstance(item, dict) or item.get("id") not in original:
                raise ApiError("The edited report is not in the expected shape.")
            kept = dict(original[item["id"]])
            kept["title"] = _text(item.get("title", kept["title"]), 200)
            kept["markdown"] = _text(item.get("markdown", kept["markdown"]), 20_000)
            if "table" in kept:
                kept["table"] = _table(item.get("table", kept["table"]))
            sections.append(kept)
        changes["content"] = {**report["content"], "sections": sections}
        if paper_notes.size_of(changes["content"]) > MAX_CONTENT:
            raise ApiError("That report is too long to save.")
    app.db.table("research_reports").update(changes).eq("id", report_id).eq("user_id", user_id).execute()
    return get(app, user_id, report_id)


def add_column(app, user_id: str, report_id: str, name: str) -> dict:
    report = _row(app, user_id, report_id)
    if report["kind"] != "matrix" or report["status"] != "ready":
        raise ApiError("Columns can be added to a finished literature matrix.")
    name = name.strip()[:120]
    if not name:
        raise ApiError("Name the new column.")
    table = report["content"]["sections"][0]["table"]
    if len(table["columns"]) >= 20:
        raise ApiError("A matrix can have up to 20 columns.")
    papers = _source_papers(app, user_id, report)
    container = containers.owned(app, user_id, report["container_id"])
    cells = features.fill_column(app, container, report["sources"], papers, name)
    by_number = {s["n"]: cell for s, cell in zip(report["sources"], cells)}
    table["columns"].append(name)
    for row in table["rows"]:
        # Rows are matched by their citation, in case the student removed or reordered any.
        row.append(next((cell for n, cell in by_number.items() if f"[P{n}]" in row[0]), ""))
    app.db.table("research_reports").update({"content": report["content"], "updated_at": containers.now()}) \
        .eq("id", report_id).eq("user_id", user_id).execute()
    return get(app, user_id, report_id)


def regenerate_section(app, user_id: str, report_id: str, key: str, instruction: str) -> dict:
    report = _row(app, user_id, report_id)
    if report["kind"] != "methodology" or report["status"] != "ready" or key not in dict(features.METHOD_SECTIONS):
        raise ApiError("That section cannot be rewritten.")
    papers = _source_papers(app, user_id, report)
    container = containers.owned(app, user_id, report["container_id"])
    text = features.rewrite_section(app, container, report["sources"], papers, report["options"],
                                    report["content"], key, instruction.strip()[:500])
    for item in report["content"]["sections"]:
        if item.get("key") == key:
            item["markdown"] = text
    app.db.table("research_reports").update({"content": report["content"], "updated_at": containers.now()}) \
        .eq("id", report_id).eq("user_id", user_id).execute()
    return get(app, user_id, report_id)


def regenerate(app, user_id: str, report_id: str) -> dict:
    """A new report with the same papers and options. The old one is kept."""
    old = _row(app, user_id, report_id)
    return create(app, user_id, old["container_id"], old["kind"],
                  [s["paper_id"] for s in old["sources"]], old["options"])


def delete(app, user_id: str, report_id: str) -> None:
    _row(app, user_id, report_id)
    app.db.table("research_reports").delete().eq("id", report_id).eq("user_id", user_id).execute()


def saved_topics(app, user_id: str, container_id: str) -> list:
    return app.db.table("research_saved_topics").select("id, title, data, created_at") \
        .eq("container_id", container_id).eq("user_id", user_id).order("created_at", desc=True).execute().data


def save_topic(app, user_id: str, report_id: str, section_id: str) -> dict:
    report = _row(app, user_id, report_id)
    found = next((s for s in report["content"].get("sections", [])
                  if s["id"] == section_id and s.get("saveable")), None)
    if not found:
        raise ApiError("That topic was not found.", 404)
    row = {"container_id": report["container_id"], "user_id": user_id, "title": found["title"],
           "data": {"markdown": found["markdown"], "meta": found.get("meta", []), "sources": report["sources"]}}
    return app.db.table("research_saved_topics").upsert(row, on_conflict="container_id,title").execute().data[0]


def remove_topic(app, user_id: str, topic_id: str) -> None:
    app.db.table("research_saved_topics").delete().eq("id", topic_id).eq("user_id", user_id).execute()
