"""The numbers: overview, usage and warnings, and the limits that apply to everyone."""
import calendar
from datetime import datetime, timedelta, timezone

from ..catalog import FEATURES, STUDENT_FEATURES
from . import activity, checks, providers

NUMBERS = {
    "free_daily": "Free plan, actions a day", "free_monthly": "Free plan, actions a month",
    "premium_daily": "Premium plan, actions a day", "premium_monthly": "Premium plan, actions a month",
    "anonymous_daily": "Visitors who are not signed in, actions a day", "total_daily": "Everyone together, actions a day",
}
CAPS = {"daily_spend_cap": "Daily spend cap", "monthly_spend_cap": "Monthly spend cap"}
SUMS = ("requests", "failed", "input_tokens", "output_tokens", "cost")


def _add(rows: list) -> dict:
    return {key: float(sum(float(r[key]) for r in rows)) if key == "cost" else sum(r[key] for r in rows) for key in SUMS}


def _feature(key: str) -> str:
    if key in FEATURES:
        return FEATURES[key].label
    return {"embeddings": "Reading documents (embeddings)", "test": "Admin tests"}.get(key, key)


def _group(rows: list, *keys: str) -> list:
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for names, items in groups.items():
        done = sum(r["requests"] - r["failed"] for r in items)
        slow = sum(r["latency_ms"] * (r["requests"] - r["failed"]) for r in items)
        out.append({**dict(zip(keys, names)), **_add(items), "latency_ms": round(slow / done) if done else None})
    return sorted(out, key=lambda r: -r["requests"])


def _now_numbers(load: dict) -> dict:
    total = {key: sum(float(row[key]) for row in load.values()) for key in
             ("minute_requests", "day_requests", "day_tokens", "day_cost", "month_requests", "month_tokens", "month_cost")}
    now = datetime.now(timezone.utc)
    passed = now.day - 1 + (now.hour + now.minute / 60) / 24
    days = calendar.monthrange(now.year, now.month)[1]
    # Too early in the month, one busy hour would be blown up into a huge number.
    total["month_forecast"] = total["month_cost"] / passed * days if passed >= 1 else None
    return total


def _actions_today(app) -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    rows = app.db.table("ai_usage").select("count").eq("subject", "total").eq("day", today).execute().data
    return rows[0]["count"] if rows else 0


def _warnings(app, setup: dict, now: dict, actions: int) -> list:
    rules = app.catalog.get().settings
    found = []

    def warn(level, title, text):
        found.append({"level": level, "title": title, "text": text})

    def near(used, limit, title, text):
        if limit is not None and limit > 0 and used >= limit * rules.warn_at / 100:
            share = min(999, round(used / limit * 100))
            warn("bad" if used >= limit else "warn", f"{title} at {share}%", text)

    if rules.ai_paused:
        warn("bad", "AI is paused", "Students cannot use any AI feature until you turn it back on in Settings.")
    if not setup["can_save_keys"]:
        warn("warn", "API keys cannot be saved yet", "Set ADMIN_ENCRYPTION_KEY on the server to add keys here.")
    for provider in setup["providers"]:
        name, health = provider["name"], provider["health"]
        if provider["enabled"] and any(not key["readable"] for key in provider["keys"]):
            warn("bad", f"A {name} key cannot be read", "ADMIN_ENCRYPTION_KEY has changed. Replace the key to use it again.")
        if health["state"] == "rejected":
            warn("bad", f"{name} rejected its API key", "Replace the key. Other providers answer until then."
                 if rules.auto_fallback else "Replace the key. Automatic fallback is off, so some features may be down.")
        elif health["state"] == "limited":
            warn("warn", f"{name} has reached a limit", "Other models are answering until it resets."
                 if rules.auto_fallback else "Automatic fallback is off, so its features wait until it resets.")
        elif health["state"] == "failing":
            warn("warn", f"{name} is not answering", health.get("detail") or "Its last request failed.")
        elif health["state"] in ("off", "no_key") and provider["slug"] == "gemini":
            warn("bad", "Documents cannot be read", "Topics and document chat need Google Gemini. Turn it on and give it a key.")
        if not provider["enabled"]:
            continue
        for key, label in providers.LIMITS.items():
            if key != "requests_per_minute" and health["state"] != "limited":
                near(provider["today"]["tokens" if "tokens" in key else "requests"], provider[key],
                     f"{name}: {label.lower()}", "Recallo switches to the next model at 100%.")
        for model in provider["models"]:
            quota = model["quota"] or {}
            fresh = quota.get("seen_at", "") >= (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            if fresh and model["enabled"] and quota.get("limit_requests") and "remaining_requests" in quota:
                near(quota["limit_requests"] - quota["remaining_requests"], quota["limit_requests"],
                     f"{model['name']}: {name}'s own daily limit", "Recallo switches to the next model at 100%.")
    near(now["day_cost"], rules.daily_spend_cap, "Daily spending", "Paid models stop at 100%. Free models keep working.")
    near(now["month_cost"], rules.monthly_spend_cap, "Monthly spending", "Paid models stop at 100%. Free models keep working.")
    near(actions, rules.total_daily, "Today's AI actions", "At 100% nobody can use AI until midnight UTC.")
    return sorted(found, key=lambda w: w["level"] != "bad")


def overview(app) -> dict:
    setup, now, actions = providers.overview(app), _now_numbers(app.meter.load()), _actions_today(app)
    return {
        "students": app.db.rpc("admin_student_counts", {}).execute().data[0],
        "now": now,
        "days": app.db.rpc("admin_usage_days", {"p_days": 30}).execute().data,
        "providers": [{key: p[key] for key in ("id", "name", "slug", "health", "latency_ms", "today")}
                      for p in setup["providers"]],
        "warnings": _warnings(app, setup, now, actions),
        "activity": activity.recent(app, size=6)["items"],
        "monthly_spend_cap": app.catalog.get().settings.monthly_spend_cap,
    }


def usage(app, days: int) -> dict:
    series = app.db.rpc("admin_usage_days", {"p_days": days}).execute().data
    split = app.db.rpc("admin_usage_split", {"p_since": series[0]["day"]}).execute().data
    load = app.meter.load()
    setup, now, actions = providers.overview(app), _now_numbers(load), _actions_today(app)
    names = {p["slug"]: p["name"] for p in setup["providers"]}
    for row in split:
        row["provider"] = names.get(row["provider"], "Removed provider")
        row["feature"] = _feature(row["feature"])
    errors = app.db.table("ai_requests").select("created_at, provider, model, feature, status, http_status, error") \
        .neq("status", "ok").order("id", desc=True).limit(12).execute().data
    for row in errors:
        row["provider"], row["feature"] = names.get(row["provider"], "Removed provider"), _feature(row["feature"])
    return {
        "now": now, "days": series, "totals": _add(series), "by_provider": _group(split, "provider"),
        "by_model": _group(split, "provider", "model"), "by_feature": _group(split, "feature"), "errors": errors,
        "providers": [{**{key: p[key] for key in ("id", "name", "health", "today", *providers.LIMITS)},
                       "minute_requests": load.get(p["slug"], {}).get("minute_requests", 0),
                       "models": [{"name": m["name"], "quota": m["quota"]} for m in p["models"] if m["quota"]]}
                      for p in setup["providers"]],
        "warnings": _warnings(app, setup, now, actions), "actions_today": actions, "limits": limits(app),
    }


def limits(app) -> dict:
    """The saved values, with the ones that apply when a field is empty."""
    row, rules = app.catalog.raw()["settings"], app.catalog.get().settings
    keys = (*NUMBERS, *CAPS, "warn_at", "ai_paused", "disabled_features")
    values = {key: row[key] for key in keys}
    for key in CAPS:
        values[key] = float(row[key]) if row[key] is not None else None
    return {"values": values, "defaults": {key: getattr(rules, key) for key in ("free_daily", "anonymous_daily", "total_daily")},
            "features": [{"key": key, "label": FEATURES[key].label} for key in STUDENT_FEATURES]}


def save_limits(app, actor: dict, body: dict) -> dict:
    old, values = app.catalog.raw()["settings"], {}
    for key, label in NUMBERS.items():
        if key in body:
            values[key] = checks.number(body[key], label, high=10_000_000)
    for key, label in CAPS.items():
        if key in body:
            values[key] = checks.number(body[key], label, high=1_000_000, whole=False)
    if values.get("premium_daily", 0) is None:
        values["premium_daily"] = 300
    if "warn_at" in body:
        values["warn_at"] = checks.number(body["warn_at"], "Warn at", low=1, high=100) or 80
    if "ai_paused" in body:
        values["ai_paused"] = checks.flag(body, "ai_paused", "Pause AI")
    if "disabled_features" in body:
        values["disabled_features"] = checks.choices(body["disabled_features"], STUDENT_FEATURES, "features")
    changed = {k: v for k, v in values.items() if (float(old[k]) if k in CAPS and old[k] is not None else old[k]) != v}
    if changed:
        app.db.table("app_settings").update(changed).eq("id", 1).execute()
        app.catalog.refresh()
        labels = {**NUMBERS, **CAPS, "warn_at": "Warn at (%)"}
        for key, value in changed.items():
            if key == "ai_paused":
                activity.record(app, actor, "limits", "Paused AI for students" if value else "Turned AI back on for students")
            elif key == "disabled_features":
                activity.record(app, actor, "limits", "Changed which features are off for everyone",
                                ", ".join(FEATURES[k].label for k in value) or "None")
            else:
                activity.record(app, actor, "limits", f"Set {labels[key][0].lower()}{labels[key][1:]}",
                                "No limit" if value is None else f"{value:g}")
    return limits(app)
