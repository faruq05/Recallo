"""The admin panel: who gets in, what each role may change, and that a change reaches the students' app."""
import json
import uuid

import fake_ai
import pytest
import requests
from recallo import auth
from recallo.services.vault import Vault

from conftest import ANON_KEY, SUPABASE_URL

PASSWORD = "first-password-123"


class Admin:
    """An admin account, signed in the way the panel does it."""

    def __init__(self, client, email, password=PASSWORD):
        self.client, self.email = client, email
        reply = requests.post(f"{SUPABASE_URL}/auth/v1/token?grant_type=password", headers={"apikey": ANON_KEY},
                              json={"email": email, "password": password}, timeout=20)
        self.signed_in = reply.ok
        self.headers = {"Authorization": f"Bearer {reply.json().get('access_token')}"}

    def call(self, method, path, body=None, status=200):
        reply = self.client.open(f"/api/admin{path}", method=method, json=body, headers=self.headers)
        assert reply.status_code == status, reply.json
        return reply.json


def new_email():
    return f"admin-{uuid.uuid4().hex[:10]}@example.com"


@pytest.fixture()
def db(app):
    return app.extensions["recallo"].db


@pytest.fixture()
def master(client, db):
    """A Master Admin made for one test. An existing one is put back afterwards, with the AI setup."""
    before = db.table("admin_members").select("*").eq("role", "master").execute().data
    settings = db.table("app_settings").select("*").execute().data[0]
    client.application.extensions["recallo"].catalog.raw()  # fills the tables the first time
    routes = db.table("ai_routes").select("*").execute().data
    providers = db.table("ai_providers").select("*").execute().data
    for row in before:
        db.table("admin_members").delete().eq("user_id", row["user_id"]).execute()
    email = new_email()
    made = client.post("/api/admin/setup", json={"code": "setup-code-for-tests", "name": "Mina", "email": email,
                                                 "password": PASSWORD})
    assert made.status_code == 201, made.json
    yield Admin(client, email)
    for row in db.table("admin_members").select("user_id, email").like("email", "admin-%@example.com").execute().data:
        db.auth.admin.delete_user(row["user_id"])
    db.table("ai_providers").delete().like("slug", "custom-%").execute()
    db.table("ai_keys").delete().neq("name", "").execute()
    db.table("ai_models").delete().like("name", "fake/%").execute()
    db.table("app_settings").upsert(settings).execute()
    db.table("ai_routes").upsert(routes).execute()
    db.table("ai_providers").upsert(providers).execute()
    for row in before:
        db.table("admin_members").insert(row).execute()


def member(master, role="admin", permissions=(), password="their-own-password"):
    """Invite someone and let them choose their own password."""
    email = new_email()
    master.call("POST", "/members", {"name": "Sam", "email": email, "password": PASSWORD, "role": role,
                                     "permissions": list(permissions)}, 201)
    person = Admin(master.client, email)
    person.call("GET", "/overview", status=403)
    person.call("POST", "/me/password", {"current": PASSWORD, "password": password})
    person.id = person.call("GET", "/me")["user_id"]
    return person


def provider(admin, slug):
    return next(p for p in admin.call("GET", "/providers")["providers"] if p["slug"] == slug)


def chat(client, person=None, text="What is osmosis?"):
    return client.post("/api/chat", json={"message": text}, headers=person.headers if person else {})


# Getting in ------------------------------------------------------------------------------

def test_setup_needs_the_code_and_works_only_once(client, master):
    assert client.get("/api/admin/setup").json == {"needed": False}
    again = client.post("/api/admin/setup", json={"code": "setup-code-for-tests", "name": "Eve", "email": new_email(),
                                                  "password": PASSWORD})
    assert again.status_code == 409


def test_setup_refuses_a_wrong_code(client, master, db):
    db.table("admin_members").delete().eq("email", master.email).execute()
    assert client.get("/api/admin/setup").json == {"needed": True}
    for code in ("", "wrong", None):
        reply = client.post("/api/admin/setup", json={"code": code, "name": "Eve", "email": new_email(), "password": PASSWORD})
        assert reply.status_code == 403
    assert client.get("/api/admin/setup").json == {"needed": True}


def test_students_and_visitors_are_kept_out_of_every_admin_address(app, client, alice, master):
    rules = [r for r in app.url_map.iter_rules() if r.rule.startswith("/api/admin/") and not r.rule.endswith("/setup")]
    assert len(rules) > 25
    for rule in rules:
        path = rule.rule.replace("<uuid:", "<")
        for name in rule.arguments:
            path = path.replace(f"<{name}>", str(uuid.uuid4()))
        for method in rule.methods - {"HEAD", "OPTIONS"}:
            assert client.open(path, method=method, json={}).status_code == 401, path
            assert client.open(path, method=method, json={}, headers=alice.headers).status_code == 403, path


def test_a_viewer_can_read_everything_and_change_nothing(app, client, master):
    viewer = member(master, "viewer", ["keys", "students"])
    assert viewer.call("GET", "/me")["permissions"] == []
    for path in ("/overview", "/usage", "/providers", "/students", "/members", "/activity", "/limits"):
        viewer.call("GET", path)
    for rule in app.url_map.iter_rules():
        if not rule.rule.startswith("/api/admin/") or rule.rule.endswith("/setup") or "/me" in rule.rule[-12:]:
            continue
        path = rule.rule.replace("<uuid:", "<")
        for name in rule.arguments:
            path = path.replace(f"<{name}>", str(uuid.uuid4()))
        for method in rule.methods & {"POST", "PUT", "DELETE"}:
            assert client.open(path, method=method, json={}, headers=viewer.headers).status_code == 403, path


def test_an_admin_can_change_only_what_they_were_given(master, alice):
    admin = member(master, "admin", ["students"])
    admin.call("PUT", f"/students/{alice.id}", {"plan": "premium"})
    admin.call("PUT", "/limits", {"warn_at": 70}, 403)
    admin.call("PUT", "/routing", {"auto_fallback": False}, 403)
    admin.call("POST", "/keys", {}, 403)
    admin.call("POST", "/members", {}, 403)
    # A change of permissions applies to the next request.
    master.call("PUT", f"/members/{admin.id}", {"permissions": ["limits"]})
    admin.call("PUT", f"/students/{alice.id}", {"plan": "free"}, 403)
    admin.call("PUT", "/limits", {"warn_at": 70})


def test_deactivating_and_resetting_a_member(master):
    admin = member(master)
    master.call("PUT", f"/members/{admin.id}", {"active": False})
    assert admin.client.get("/api/admin/me", headers=admin.headers).status_code in (401, 403)
    assert not Admin(master.client, admin.email, "their-own-password").signed_in
    master.call("PUT", f"/members/{admin.id}", {"active": True})
    assert Admin(master.client, admin.email, "their-own-password").signed_in

    master.call("POST", f"/members/{admin.id}/password", {"password": "short"}, 400)
    master.call("POST", f"/members/{admin.id}/password", {"password": "given-by-master"})
    assert not Admin(master.client, admin.email, "their-own-password").signed_in
    back = Admin(master.client, admin.email, "given-by-master")
    assert back.call("GET", "/me")["must_change_password"]
    back.call("POST", "/me/password", {"current": "wrong", "password": "another-password"}, 400)
    back.call("GET", "/students", status=403)

    me = master.call("GET", "/me")["user_id"]
    master.call("PUT", f"/members/{me}", {"active": False}, 403)
    master.call("DELETE", f"/members/{admin.id}")
    assert not Admin(master.client, admin.email, "given-by-master").signed_in


def test_a_students_email_cannot_become_an_admin_and_admins_are_not_students(master, alice):
    master.call("POST", "/members", {"name": "A", "email": alice.email, "password": PASSWORD, "role": "admin"}, 409)
    found = master.call("GET", f"/students?search={master.email}")
    assert found["students"] == [] and found["total"] == 0


# Providers ---------------------------------------------------------------------------------

def test_keys_are_encrypted_used_and_never_sent_back(client, master, db):
    groq = provider(master, "groq")
    secret = "-".join(["gsk_made", "up", "for", "this", "test", "0001"])
    key = master.call("POST", "/keys", {"provider_id": groq["id"], "name": "Main", "key": secret}, 201)
    row = db.table("ai_keys").select("*").eq("id", key["id"]).execute().data[0]
    assert secret not in json.dumps(row)
    assert Vault("test-only").open(row["secret"], key["id"]) == secret
    assert Vault("something else").open(row["secret"], key["id"]) is None

    # The very next question uses it, without a restart.
    fake_ai.keys_seen.clear()
    assert chat(client).status_code == 200
    assert fake_ai.keys_seen == [secret]

    for path in ("/providers", "/overview", "/usage", "/activity", "/limits"):
        page = json.dumps(master.call("GET", path))
        assert secret not in page and row["secret"] not in page
    shown = provider(master, "groq")["keys"]
    assert [k["hint"] for k in shown] == ["gsk_••••0001", "••••"]

    master.call("PUT", f"/keys/{key['id']}", {"key": "gsk_made-up-for-this-test-0002"})
    fake_ai.keys_seen.clear()
    chat(client)
    assert fake_ai.keys_seen == ["gsk_made-up-for-this-test-0002"]
    master.call("PUT", f"/keys/{key['id']}", {"enabled": False})
    fake_ai.keys_seen.clear()
    chat(client)
    assert fake_ai.keys_seen == ["test"]
    master.call("DELETE", f"/keys/{key['id']}")


def test_a_rejected_key_falls_back_and_is_reported(client, master):
    groq = provider(master, "groq")
    master.call("PUT", f"/providers/{groq['id']}/server-key", {"enabled": False})
    master.call("POST", "/keys", {"provider_id": groq["id"], "name": "Old", "key": "bad-key-that-expired"}, 201)
    fake_ai.keys_seen.clear()
    assert "Sample answer" in chat(client).json["response"]
    assert fake_ai.keys_seen == ["bad-key-that-expired", "test"]  # Gemini answered, Groq was asked once
    assert provider(master, "groq")["health"]["state"] == "rejected"
    assert any("Groq rejected" in w["title"] for w in master.call("GET", "/overview")["warnings"])
    test = master.call("POST", f"/providers/{groq['id']}/test")
    assert not test["ok"] and test["status"] == "rejected"
    assert master.call("POST", f"/providers/{provider(master, 'gemini')['id']}/test")["models"] == ["gemini-fake"]
    # Putting a working key in clears the warning until it is used.
    master.call("PUT", f"/providers/{groq['id']}/server-key", {"enabled": True})
    key = provider(master, "groq")["keys"][0]["id"]
    master.call("PUT", f"/keys/{key}", {"key": "a-good-replacement"})
    assert provider(master, "groq")["health"]["state"] != "rejected"


def test_a_new_provider_and_model_can_answer_a_feature(client, master, alice, ai_url):
    made = master.call("POST", "/providers", {"name": "Local lab", "base_url": f"{ai_url}/", "key": "lab-key-12345"}, 201)
    assert master.call("POST", f"/providers/{made['id']}/test")["models"] == ["fake/model-a", "fake/model-b"]
    model = master.call("POST", "/models", {"provider_id": made["id"], "name": "fake/model-a"}, 201)["id"]
    master.call("POST", "/models", {"provider_id": made["id"], "name": "fake/model-a"}, 409)
    assert master.call("POST", f"/models/{model}/test")["ok"]
    old = next(f for f in master.call("GET", "/providers")["features"] if f["key"] == "chat")["model_ids"]
    master.call("PUT", "/routing", {"routes": {"chat": [model, *old]}})
    before = len(fake_ai.requests_seen)
    chat(client, alice)
    assert fake_ai.requests_seen[before]["model"] == "fake/model-a"  # the chat title uses another route

    # Moving the provider to another address forgets its keys.
    master.call("PUT", f"/providers/{made['id']}", {"base_url": f"{ai_url}/v1"})
    assert next(p for p in master.call("GET", "/providers")["providers"] if p["id"] == made["id"])["keys"] == []
    master.call("DELETE", f"/providers/{made['id']}")
    left = {f["key"]: f["model_ids"] for f in master.call("GET", "/providers")["features"]}
    assert left["chat"] == old
    master.call("PUT", "/routing", {"routes": left})  # a deleted model does not block later changes
    master.call("DELETE", f"/providers/{provider(master, 'groq')['id']}", status=400)


@pytest.mark.parametrize("url", ["http://api.example.com/v1", "https://127.0.0.1/v1", "https://169.254.169.254/latest",
                                 "https://10.0.0.8", "https://user:pw@example.com", "file:///etc/passwd", "https://[::1]/"])
def test_provider_addresses_inside_the_network_are_refused(app, master, url):
    settings = app.extensions["recallo"].settings
    object.__setattr__(settings, "allow_local_ai_urls", False)
    try:
        master.call("POST", "/providers", {"name": "Sneaky", "base_url": url}, 400)
    finally:
        object.__setattr__(settings, "allow_local_ai_urls", True)


def test_routing_order_and_fallback_switch(client, master):
    setup = master.call("GET", "/providers")
    small = next(m["id"] for p in setup["providers"] for m in p["models"] if m["name"] == "openai/gpt-oss-20b")
    master.call("PUT", "/routing", {"routes": {"chat": [small]}, "auto_fallback": False})
    before = len(fake_ai.requests_seen)
    chat(client)
    assert [r["model"] for r in fake_ai.requests_seen[before:]] == ["openai/gpt-oss-20b"]
    fake_ai.limited.add("openai/gpt-oss-20b")
    try:
        assert chat(client).status_code == 503
        client.application.extensions["recallo"].llm.resting.clear()
        # With an empty list the feature follows the provider order.
        order = sorted((p["id"] for p in setup["providers"]), key=lambda i: i != provider(master, "gemini")["id"])
        master.call("PUT", "/routing", {"routes": {"chat": []}, "auto_fallback": True, "provider_ids": order})
        before = len(fake_ai.requests_seen)
        assert chat(client).status_code == 200
        assert "contents" in fake_ai.requests_seen[before]
    finally:
        fake_ai.limited.clear()
    master.call("PUT", "/routing", {"routes": {"chat": ["nope"]}}, 409)
    master.call("PUT", "/routing", {"provider_ids": []}, 409)


def test_a_provider_limit_moves_to_the_next_provider(client, master, db):
    groq = provider(master, "groq")
    chat(client)
    master.call("PUT", f"/providers/{groq['id']}", {"requests_per_day": 1})
    before = len(fake_ai.requests_seen)
    assert chat(client).status_code == 200
    assert "contents" in fake_ai.requests_seen[before]
    assert provider(master, "groq")["health"]["state"] == "limited"
    master.call("PUT", f"/providers/{groq['id']}", {"requests_per_day": 0}, 400)


def test_paid_models_and_the_spend_cap(client, master, alice, bob, db):
    setup = master.call("GET", "/providers")
    big = next(m["id"] for p in setup["providers"] for m in p["models"] if m["name"] == "openai/gpt-oss-120b")
    master.call("PUT", f"/models/{big}", {"paid": True, "input_price": 2, "output_price": 10})
    try:
        def first_model(person):
            before = len(fake_ai.requests_seen)
            assert chat(client, person).status_code == 200
            return fake_ai.requests_seen[before].get("model")

        assert first_model(alice) != "openai/gpt-oss-120b"
        master.call("PUT", f"/students/{alice.id}", {"plan": "premium"})
        master.call("PUT", "/routing", {"paid_models": "premium"})
        assert first_model(bob) != "openai/gpt-oss-120b"
        assert first_model(alice) == "openai/gpt-oss-120b"
        # 1,000 tokens in and 200 out: $0.002 + $0.002
        row = db.table("ai_requests").select("*").eq("user_id", alice.id).eq("model", "openai/gpt-oss-120b").execute().data[0]
        assert float(row["cost"]) == pytest.approx(0.004) and (row["input_tokens"], row["output_tokens"]) == (1000, 200)
        master.call("PUT", "/limits", {"monthly_spend_cap": 0.001}, 200)
        assert first_model(alice) != "openai/gpt-oss-120b"
    finally:
        master.call("PUT", f"/models/{big}", {"paid": False, "input_price": 0, "output_price": 0})


# Students ------------------------------------------------------------------------------------

def test_student_limits_features_and_usage(client, master, alice):
    path = f"/students/{alice.id}"
    chat(client, alice)
    seen = master.call("GET", path)
    assert seen["used_today"] == 1 and seen["tokens"] >= 1200 and seen["requests"] >= 1
    assert seen["by_feature"][0]["label"] == "AI chat" or len(seen["by_feature"]) == 2
    master.call("PUT", path, {"daily_limit": 2})
    assert chat(client, alice).status_code == 200
    blocked = chat(client, alice)
    assert blocked.status_code == 429 and "today's limit" in blocked.json["error"]
    master.call("PUT", path, {"daily_limit": None, "monthly_limit": 2})
    assert "this month's limit" in chat(client, alice).json["error"]
    master.call("PUT", path, {"monthly_limit": None, "disabled_features": ["chat"]})
    assert chat(client, alice).status_code == 403
    assert client.get("/api/conversations", headers=alice.headers).status_code == 200
    master.call("PUT", path, {"disabled_features": []})
    assert chat(client, alice).status_code == 200
    for bad in ({"plan": "gold"}, {"daily_limit": -1}, {"daily_limit": 1.5}, {"daily_limit": True},
                {"disabled_features": ["nope"]}, {"disabled_features": "chat"}, {"suspended": "yes"}):
        master.call("PUT", path, bad, 400)
    assert master.call("GET", f"/students?search={alice.email.upper()}")["total"] == 1


def test_suspending_signs_the_student_out_and_can_be_undone(client, master, alice):
    assert chat(client, alice).status_code == 200
    master.call("PUT", f"/students/{alice.id}", {"suspended": True})
    assert chat(client, alice).status_code in (401, 403)
    login = {"json": {"email": alice.email, "password": "test-password-123"}, "headers": {"apikey": ANON_KEY}, "timeout": 20}
    assert not requests.post(f"{SUPABASE_URL}/auth/v1/token?grant_type=password", **login).ok
    assert master.call("GET", f"/students?filter=suspended&search={alice.email}")["total"] == 1
    master.call("PUT", f"/students/{alice.id}", {"suspended": False})
    auth._cache.clear()
    token = requests.post(f"{SUPABASE_URL}/auth/v1/token?grant_type=password", **login).json()["access_token"]
    assert client.get("/api/progress", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_limits_for_everyone_and_the_pause_switch(client, master, alice):
    master.call("PUT", "/limits", {"free_daily": 1})
    assert chat(client, alice).status_code == 200
    assert chat(client, alice).status_code == 429
    master.call("PUT", "/limits", {"free_daily": None, "disabled_features": ["chat"]})
    assert chat(client, alice).status_code == 403
    master.call("PUT", "/limits", {"disabled_features": [], "ai_paused": True})
    assert chat(client, alice).status_code == 503
    master.call("PUT", "/limits", {"ai_paused": False})
    assert chat(client, alice).status_code == 200
    for bad in ({"free_daily": "lots"}, {"warn_at": 0}, {"daily_spend_cap": -1}, {"ai_paused": 1}):
        master.call("PUT", "/limits", bad, 400)


# Reports ----------------------------------------------------------------------------------------

def test_overview_usage_and_the_activity_log(client, master, alice, db):
    chat(client, alice)
    seen = master.call("GET", "/overview")
    assert seen["students"]["total"] >= 1 and seen["now"]["day_requests"] >= 2 and len(seen["days"]) == 30
    assert seen["days"][-1]["requests"] >= 2
    usage = master.call("GET", "/usage?days=7")
    assert len(usage["days"]) == 7 and usage["totals"]["input_tokens"] >= 1000
    assert {"AI chat"} <= {f["feature"] for f in usage["by_feature"]}
    quota = next(m["quota"] for p in usage["providers"] if p["name"] == "Groq" for m in p["models"])
    assert quota["limit_requests"] == 100 and quota["remaining_requests"] == 60

    log = master.call("GET", "/activity")
    assert log["items"][0]["action"] == "Set up the admin panel" and log["items"][0]["actor_name"] == "Mina"
    assert master.call("GET", "/activity?area=keys&search=zzz%25,(")["total"] == 0
    # Nobody can rewrite the log, not even the backend.
    with pytest.raises(Exception) as error:
        db.table("admin_activity").delete().eq("id", log["items"][0]["id"]).execute()
    assert error.value.code == "42501"


def test_the_student_app_works_before_the_admin_tables_exist(settings, monkeypatch):
    """A deploy may reach the server before the new migration is run."""
    from postgrest.exceptions import APIError
    from recallo.services.access import Account, Accounts
    from recallo.services.catalog import CatalogStore

    class Missing:
        def rpc(self, *_):
            raise APIError({"code": "PGRST202", "message": "no function"})

        def table(self, *_):
            raise APIError({"code": "PGRST205", "message": "no table"})

    assert CatalogStore(settings, Missing()).get().chain("chat")[0].name == settings.groq_model
    assert Accounts(Missing()).active("someone") == Account()
