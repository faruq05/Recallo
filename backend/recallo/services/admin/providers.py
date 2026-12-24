"""AI providers, their keys, the models and the order they are tried in. Keys go in and never come out."""
import ipaddress
import socket
import time
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from postgrest.exceptions import APIError

from ...errors import ApiError
from .. import ai
from ..catalog import FEATURES, Model, Provider, built_in
from ..usage import provider_wait
from ..vault import hint
from . import activity, checks

LIMITS = {"requests_per_minute": "Requests per minute", "requests_per_day": "Requests per day",
          "tokens_per_day": "Tokens per day"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Reading -------------------------------------------------------------------------------

def _time(value) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def health(row: dict, provider: Provider, seen: dict, used: dict | None, key_changed: str | None) -> dict:
    """One word on how a provider is doing, from its latest answers and its latest test."""
    if not row["enabled"]:
        return {"state": "off", "text": "Turned off"}
    if not provider.keys:
        return {"state": "no_key", "text": "No API key"}
    if provider_wait(provider, used):
        return {"state": "limited", "text": "Reached the limit set here"}
    good, bad, why = _time(seen.get("last_ok")), _time(seen.get("last_failure")), seen.get("failure_status")
    message = seen.get("failure_error") or ""
    check = row["last_check"]
    if check:
        at = _time(check["at"])
        if check["ok"]:
            good = max(filter(None, (good, at)))
        elif not bad or at > bad:
            bad, why, message = at, check["status"], check["message"]
    changed = _time(key_changed)
    if bad and (not good or bad > good) and not (changed and changed > bad):
        recent = (datetime.now(timezone.utc) - bad).total_seconds() < 3600
        if why == "rejected":
            return {"state": "rejected", "text": "API key rejected", "detail": message}
        if recent:
            return {"state": "limited" if why == "limited" else "failing",
                    "text": "Limit reached" if why == "limited" else "Not answering", "detail": message}
    return {"state": "ok", "text": "Working"} if good else {"state": "unused", "text": "Not used yet"}


def _route(data: dict, feature: str) -> list:
    """The models chosen for a feature, without ones that were deleted since."""
    known = {row["id"] for row in data["models"]}
    return [model_id for model_id in data["routes"].get(feature, []) if model_id in known]


def overview(app) -> dict:
    """Everything the provider, key and model pages show. Encrypted keys are left out here."""
    data = app.catalog.raw()
    catalog = app.catalog.get()
    load = app.meter.load()
    seen = {row["provider"]: row for row in app.db.rpc("admin_provider_health", {}).execute().data}
    built = {slug: key for slug, _, _, _, key, _ in built_in(app.settings)}
    live = {p.id: p for p in catalog.providers}

    providers = []
    for row in data["providers"]:
        slug, provider = row["slug"], live.get(row["id"])
        if not provider:  # added a moment ago by someone else
            continue
        used = load.get(slug)
        keys = [{"id": key["id"], "name": key["name"], "hint": key["hint"], "enabled": key["enabled"],
                 "created_at": key["replaced_at"] or key["created_at"], "from_server": False,
                 "readable": not key["enabled"] or any(k.id == key["id"] for k in provider.keys)}
                for key in data["keys"] if key["provider_id"] == row["id"]]
        changed = max((key["created_at"] for key in keys), default=None)
        if built.get(slug):
            keys.append({"id": "env", "name": "From the server's settings", "hint": hint(built[slug]),
                         "enabled": row["use_env_key"], "created_at": None, "from_server": True, "readable": True})
        providers.append({
            "id": row["id"], "slug": slug, "name": row["name"], "kind": row["kind"], "base_url": provider.base_url,
            "built_in": slug in built, "enabled": row["enabled"], "priority": row["priority"],
            **{key: row[key] for key in LIMITS}, "keys": keys, "last_check": row["last_check"],
            "health": health(row, provider, seen.get(slug, {}), used, changed),
            "latency_ms": seen.get(slug, {}).get("latency_ms"),
            "today": {"requests": used["day_requests"] if used else 0, "tokens": used["day_tokens"] if used else 0,
                      "cost": float(used["day_cost"]) if used else 0},
            "models": [{"id": m["id"], "name": m["name"], "enabled": m["enabled"], "paid": m["paid"],
                        "input_price": float(m["input_price"]), "output_price": float(m["output_price"]),
                        "quota": m["quota"]} for m in data["models"] if m["provider_id"] == row["id"]],
        })
    return {
        "providers": providers,
        "features": [{"key": key, "label": feature.label, "model_ids": _route(data, key),
                      "now": [{"id": m.id, "name": m.name, "provider": m.provider.name} for m in catalog.chain(key)]}
                     for key, feature in FEATURES.items()],
        "settings": {"auto_fallback": catalog.settings.auto_fallback, "paid_models": catalog.settings.paid_models},
        "embedding_model": app.settings.embedding_model,
        "can_save_keys": app.catalog.vault.ready,
    }


def _provider(app, provider_id: str) -> dict:
    rows = app.db.table("ai_providers").select("*").eq("id", provider_id).execute().data
    if not rows:
        raise ApiError("That provider no longer exists.", 404)
    return rows[0]


def _is_built_in(row: dict) -> bool:
    return row["slug"] in ("groq", "gemini", "openrouter")


# Providers -------------------------------------------------------------------------------

def _address(app, body: dict) -> str:
    """Only public https addresses, so the panel cannot be used to reach inside the server's network."""
    url = checks.text(body, "base_url", "Address", 300).rstrip("/")
    parts = urlparse(url)
    if app.settings.allow_local_ai_urls and parts.scheme in ("http", "https") and parts.hostname:
        return url
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise ApiError("The address must start with https:// and point to the provider's API.")
    try:
        found = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443)}
    except (OSError, ValueError, UnicodeError) as error:
        raise ApiError("That address could not be found. Check the spelling.") from error
    if not all(ipaddress.ip_address(address).is_global for address in found):
        raise ApiError("That address is not a public one.")
    return url


def add_provider(app, actor: dict, body: dict) -> dict:
    name, url = checks.text(body, "name", "Name", 60), _address(app, body)
    last = app.db.table("ai_providers").select("priority").order("priority", desc=True).limit(1).execute().data
    row = app.db.table("ai_providers").insert({
        "slug": f"custom-{uuid.uuid4().hex[:8]}", "name": name, "kind": "openai", "base_url": url,
        "priority": (last[0]["priority"] if last else 0) + 10}).execute().data[0]
    activity.record(app, actor, "providers", "Added a provider", name)
    if body.get("key"):
        add_key(app, actor, {"provider_id": row["id"], "name": "Main key", "key": body["key"]})
    app.catalog.refresh()
    return {"id": row["id"]}


def change_provider(app, actor: dict, provider_id: str, body: dict) -> None:
    row = _provider(app, provider_id)
    values, done = {}, []
    if "enabled" in body and checks.flag(body, "enabled", "The provider") != row["enabled"]:
        values["enabled"] = body["enabled"]
        done.append("Turned on a provider" if body["enabled"] else "Turned off a provider")
    if "name" in body and not _is_built_in(row):
        name = checks.text(body, "name", "Name", 60)
        if name != row["name"]:
            values["name"] = name
            done.append(f"Renamed a provider to {name}")
    limits = {key: checks.number(body[key], label, low=1) for key, label in LIMITS.items() if key in body}
    if any(row[key] != value for key, value in limits.items()):
        values.update(limits)
        done.append("Changed a provider's limits: " + ", ".join(
            f"{LIMITS[key].lower()} {value if value is not None else 'unlimited'}" for key, value in limits.items()))
    if "base_url" in body and not _is_built_in(row) and str(body["base_url"]).strip().rstrip("/") != row["base_url"]:
        values["base_url"] = _address(app, body)
        # Otherwise someone could read the saved keys by sending them to their own server.
        app.db.table("ai_keys").delete().eq("provider_id", provider_id).execute()
        done.append("Changed a provider's address and removed its keys")
    if values:
        app.db.table("ai_providers").update(values).eq("id", provider_id).execute()
        app.catalog.refresh()
        for action in done:
            activity.record(app, actor, "providers", action, values.get("name", row["name"]))


def remove_provider(app, actor: dict, provider_id: str) -> None:
    row = _provider(app, provider_id)
    if _is_built_in(row):
        raise ApiError("Recallo needs this provider's setup. You can turn it off instead.")
    app.db.table("ai_providers").delete().eq("id", provider_id).execute()
    app.catalog.refresh()
    activity.record(app, actor, "providers", "Removed a provider and its keys", row["name"])


def _get(url: str, headers: dict) -> dict:
    try:
        response = requests.get(url, headers=headers, timeout=15, allow_redirects=False)
    except requests.RequestException as error:
        raise ai.ModelFailed(0, text="Could not reach the provider") from error
    if response.status_code == 200:
        try:
            return response.json()
        except ValueError as error:
            raise ai.ModelFailed(502, text="The reply was not JSON") from error
    text = ai._error_text(response)
    status = 401 if response.status_code == 400 and "api key" in text.lower() else response.status_code
    raise ai.ModelFailed(status, text=text)


def _reach(provider: Provider, key: str) -> dict:
    """Check a key without using up any quota. Returns what the provider offers."""
    if provider.kind == "gemini":
        data = _get(f"{provider.base_url}/models?pageSize=200", {"x-goog-api-key": key})
        return {"models": [m["name"].removeprefix("models/") for m in data.get("models", [])
                           if "generateContent" in m.get("supportedGenerationMethods", [])]}
    headers = {"Authorization": f"Bearer {key}"}
    # OpenRouter shows its models to anyone, so ask about the key itself first.
    account = _get(f"{provider.base_url}/key", headers).get("data") or {} if provider.slug == "openrouter" else {}
    data = _get(f"{provider.base_url}/models", headers)
    names = [m["id"] for m in data.get("data") or [] if isinstance(m, dict) and isinstance(m.get("id"), str)]
    return {"models": names[:500], "credit_left": account.get("limit_remaining")}


def _why(error: ai.ModelFailed) -> tuple:
    """(status, message) for a failed test."""
    if error.status in (401, 403):
        return "rejected", "The provider rejected this API key"
    if error.status == 429:
        return "limited", "The key works, but its limit is used up for now"
    if error.status == 0:
        return "error", "The provider could not be reached"
    return "error", error.text or f"The provider answered with error {error.status}"


def test_provider(app, actor: dict, provider_id: str) -> dict:
    row = _provider(app, provider_id)
    app.catalog.refresh()
    provider = next(p for p in app.catalog.get().providers if p.id == provider_id)
    if not provider.keys:
        raise ApiError("Add an API key first.")
    started, offer = time.monotonic(), {}
    try:
        offer = _reach(provider, provider.keys[0].secret)
        status, message = "ok", "Connected"
    except ai.ModelFailed as error:
        status, message = _why(error)
    check = {"ok": status == "ok", "status": status, "message": message, "at": _now(),
             "latency_ms": round((time.monotonic() - started) * 1000), "credit_left": offer.get("credit_left")}
    app.db.table("ai_providers").update({"last_check": check}).eq("id", provider_id).execute()
    activity.record(app, actor, "providers", f"Tested a provider: {message}", row["name"], ok=check["ok"])
    return {**check, "models": offer.get("models", [])}


# Keys ---------------------------------------------------------------------------------------

def _secret(value) -> str:
    key = value.strip() if isinstance(value, str) else ""
    if len(key) < 8 or len(key) > 500 or not key.isascii() or any(c.isspace() for c in key):
        raise ApiError("Paste the whole API key, without spaces.")
    return key


def add_key(app, actor: dict, body: dict) -> dict:
    row = _provider(app, str(body.get("provider_id") or ""))
    name, key = checks.text(body, "name", "Name", 60), _secret(body.get("key"))
    key_id = str(uuid.uuid4())
    app.db.table("ai_keys").insert({"id": key_id, "provider_id": row["id"], "name": name, "hint": hint(key),
                                    "secret": app.catalog.vault.seal(key, key_id)}).execute()
    app.catalog.refresh()
    activity.record(app, actor, "keys", "Added an API key", f"{row['name']}: {name} ({hint(key)})")
    return {"id": key_id}


def _key(app, key_id: str) -> dict:
    rows = app.db.table("ai_keys").select("id, name, hint, enabled, provider_id, ai_providers(name)") \
        .eq("id", key_id).execute().data
    if not rows:
        raise ApiError("That API key no longer exists.", 404)
    return rows[0]


def change_key(app, actor: dict, key_id: str, body: dict) -> None:
    row = _key(app, key_id)
    label = f"{row['ai_providers']['name']}: {row['name']}"
    if body.get("key"):
        key = _secret(body["key"])
        app.db.table("ai_keys").update({"secret": app.catalog.vault.seal(key, key_id), "hint": hint(key),
                                        "enabled": True, "replaced_at": _now()}).eq("id", key_id).execute()
        activity.record(app, actor, "keys", "Replaced an API key", f"{label} ({hint(key)})")
    elif "enabled" in body:
        enabled = checks.flag(body, "enabled", "The key")
        app.db.table("ai_keys").update({"enabled": enabled}).eq("id", key_id).execute()
        activity.record(app, actor, "keys", f"{'Enabled' if enabled else 'Disabled'} an API key",
                        f"{label} ({row['hint']})")
    app.catalog.refresh()


def use_server_key(app, actor: dict, provider_id: str, body: dict) -> None:
    row, enabled = _provider(app, provider_id), checks.flag(body, "enabled", "The key")
    app.db.table("ai_providers").update({"use_env_key": enabled}).eq("id", provider_id).execute()
    app.catalog.refresh()
    activity.record(app, actor, "keys", f"{'Enabled' if enabled else 'Disabled'} the key from the server's settings",
                    row["name"])


def remove_key(app, actor: dict, key_id: str) -> None:
    row = _key(app, key_id)
    app.db.table("ai_keys").delete().eq("id", key_id).execute()
    app.catalog.refresh()
    activity.record(app, actor, "keys", "Deleted an API key", f"{row['ai_providers']['name']}: {row['name']} ({row['hint']})")


# Models and routing ---------------------------------------------------------------------------

def _model_values(body: dict) -> dict:
    values = {}
    for key, label in (("enabled", "The model"), ("paid", "Paid")):
        if key in body:
            values[key] = checks.flag(body, key, label)
    for key, label in (("input_price", "Input price"), ("output_price", "Output price")):
        if key in body:
            values[key] = checks.number(body[key], label, high=10_000, whole=False) or 0
    return values


def add_model(app, actor: dict, body: dict) -> dict:
    provider = _provider(app, str(body.get("provider_id") or ""))
    name = checks.text(body, "name", "Model name", 120)
    if ".." in name or any(c.isspace() or c in "?#\\" for c in name):
        raise ApiError("Use the model's exact API name, without spaces.")
    try:
        row = app.db.table("ai_models").insert(
            {"provider_id": provider["id"], "name": name, **_model_values(body)}).execute().data[0]
    except APIError as error:
        if error.code == "23505":
            raise ApiError("That model is already in the list.", 409) from error
        raise
    app.catalog.refresh()
    activity.record(app, actor, "models", "Added a model", f"{provider['name']}: {name}")
    return {"id": row["id"]}


def _model(app, model_id: str) -> dict:
    rows = app.db.table("ai_models").select("*, ai_providers(name)").eq("id", model_id).execute().data
    if not rows:
        raise ApiError("That model no longer exists.", 404)
    return rows[0]


def change_model(app, actor: dict, model_id: str, body: dict) -> None:
    row, values = _model(app, model_id), _model_values(body)
    values = {k: v for k, v in values.items() if (float(row[k]) if "price" in k else row[k]) != v}
    if not values:
        return
    app.db.table("ai_models").update(values).eq("id", model_id).execute()
    app.catalog.refresh()
    label = f"{row['ai_providers']['name']}: {row['name']}"
    if "enabled" in values:
        activity.record(app, actor, "models", "Turned on a model" if values["enabled"] else "Turned off a model", label)
    if values.keys() - {"enabled"}:
        activity.record(app, actor, "models", "Changed a model's price", label)


def remove_model(app, actor: dict, model_id: str) -> None:
    row = _model(app, model_id)
    app.db.table("ai_models").delete().eq("id", model_id).execute()
    app.catalog.refresh()
    activity.record(app, actor, "models", "Removed a model", f"{row['ai_providers']['name']}: {row['name']}")


def test_model(app, actor: dict, model_id: str) -> dict:
    """Ask the model one short question, as the app would."""
    row = _model(app, model_id)
    app.catalog.refresh()
    model: Model = next(m for m in app.catalog.get().models if m.id == model_id)
    if not model.provider.keys:
        raise ApiError("Add an API key for this provider first.")
    started, tokens_in, tokens_out, quota, http = time.monotonic(), 0, 0, None, 200
    try:
        reply = ai.ask_model(model, model.provider.keys[0].secret, [{"role": "user", "content": "Reply with the word ready."}],
                             max_tokens=300, timeout=30)
        tokens_in, tokens_out, quota = reply.tokens_in, reply.tokens_out, reply.quota
        status, message = ("ok", "The model answered") if reply.text.strip() else ("error", "The model sent an empty answer")
    except ai.ModelFailed as error:
        status, message = _why(error)
        http, quota = error.status, error.quota
    app.meter.record("test", model, started, status=status, http=http, tokens_in=tokens_in, tokens_out=tokens_out,
                     quota=quota, error="" if status == "ok" else message)
    activity.record(app, actor, "models", f"Tested a model: {message}", f"{row['ai_providers']['name']}: {row['name']}",
                    ok=status == "ok")
    return {"ok": status == "ok", "message": message, "latency_ms": round((time.monotonic() - started) * 1000)}


def save_routing(app, actor: dict, body: dict) -> None:
    """Provider order, the models each feature tries, automatic fallback and paid models."""
    data = app.catalog.raw()
    order, routes = body.get("provider_ids"), body.get("routes")
    known = {row["id"]: row for row in data["providers"]}
    if order is not None:
        if not isinstance(order, list) or sorted(map(str, order)) != sorted(known):
            raise ApiError("The list of providers has changed. Reload the page and try again.", 409)
        if order != [row["id"] for row in data["providers"]]:
            for place, provider_id in enumerate(order, 1):
                app.db.table("ai_providers").update({"priority": place * 10}).eq("id", provider_id).execute()
            activity.record(app, actor, "models", "Changed the provider order",
                            ", ".join(known[provider_id]["name"] for provider_id in order))
    if routes is not None:
        models = {row["id"]: row["name"] for row in data["models"]}
        if not isinstance(routes, dict) or any(key not in FEATURES for key in routes):
            raise ApiError("Unknown feature.")
        for feature, ids in routes.items():
            if not isinstance(ids, list) or any(not isinstance(i, str) or i not in models for i in ids) \
                    or len(set(ids)) != len(ids):
                raise ApiError("The list of models has changed. Reload the page and try again.", 409)
            if ids != _route(data, feature):
                app.db.table("ai_routes").upsert({"feature": feature, "model_ids": ids}).execute()
                activity.record(app, actor, "models", f"Changed the models for {FEATURES[feature].label}",
                                ", then ".join(models[i] for i in ids) or "Provider order")
    values = {}
    if "auto_fallback" in body:
        values["auto_fallback"] = checks.flag(body, "auto_fallback", "Automatic fallback")
    if "paid_models" in body:
        if body["paid_models"] not in ("off", "premium", "all"):
            raise ApiError("Choose who may use paid models.")
        values["paid_models"] = body["paid_models"]
    values = {k: v for k, v in values.items() if data["settings"][k] != v}
    if values:
        app.db.table("app_settings").update(values).eq("id", 1).execute()
        if "auto_fallback" in values:
            activity.record(app, actor, "models", f"Turned {'on' if values['auto_fallback'] else 'off'} automatic fallback")
        if "paid_models" in values:
            activity.record(app, actor, "models", "Changed who may use paid models",
                            {"off": "Nobody", "premium": "Premium students", "all": "Everyone"}[values["paid_models"]])
    app.catalog.refresh()
