"""Which AI providers, keys and models Recallo may use, and in what order.

The admin panel edits these in the database. The server's own settings are the starting values,
and what the app runs on until the admin tables exist."""
import logging
import threading
import time
from dataclasses import dataclass, field

from postgrest.exceptions import APIError

from .vault import Vault

log = logging.getLogger(__name__)

# The best order for each kind of task. Measured in December 2026 on the app's own prompts and a few
# calculation questions; revisit when the free models change.
ORDERS = {
    # Chat, document questions and summaries: the best at reasoning first.
    "answer": ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gemini-3.5-flash-lite",
               "openai/gpt-oss-20b", "gemini-3.1-flash-lite"),
    # Exams, flashcards, mind maps and research reports: the most reliable JSON and instructions.
    "structured": ("openai/gpt-oss-120b", "gemini-3.5-flash-lite", "qwen/qwen3.8-27b",
                   "openai/gpt-oss-20b", "gemini-3.1-flash-lite"),
    # Titles and notes on parts of a long document: small models, to save the best one's allowance.
    "quick": ("openai/gpt-oss-20b", "gemini-3.5-flash-lite", "qwen/qwen3.8-27b",
              "gemini-3.1-flash-lite", "openai/gpt-oss-120b"),
}


@dataclass(frozen=True)
class Feature:
    label: str
    order: str
    for_students: bool = True  # False for work behind the scenes, which cannot be turned off by itself


FEATURES = {
    "chat": Feature("AI chat", "answer"),
    "documents": Feature("Document chat and summaries", "answer"),
    "topics": Feature("Topics from PDFs", "structured"),
    "exams": Feature("Exams", "structured"),
    "flashcards": Feature("Flashcards", "structured"),
    "mindmaps": Feature("Mind maps", "structured"),
    "materials": Feature("Study materials", "structured"),
    "research": Feature("Research Workspace", "structured"),
    "helpers": Feature("Chat titles and long document notes", "quick", for_students=False),
}
STUDENT_FEATURES = tuple(key for key, feature in FEATURES.items() if feature.for_students)


@dataclass(frozen=True)
class Key:
    id: str
    secret: str = field(repr=False)


@dataclass(frozen=True)
class Provider:
    id: str
    slug: str
    name: str
    kind: str
    base_url: str
    keys: tuple = ()
    enabled: bool = True
    priority: int = 100
    requests_per_minute: int | None = None
    requests_per_day: int | None = None
    tokens_per_day: int | None = None


@dataclass(frozen=True)
class Model:
    id: str
    provider: Provider
    name: str
    enabled: bool = True
    paid: bool = False
    input_price: float = 0
    output_price: float = 0

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_price + tokens_out * self.output_price) / 1_000_000


@dataclass(frozen=True)
class AppSettings:
    auto_fallback: bool = True
    paid_models: str = "off"
    daily_spend_cap: float | None = None
    monthly_spend_cap: float | None = None
    warn_at: int = 80
    ai_paused: bool = False
    disabled_features: tuple = ()
    free_daily: int = 80
    free_monthly: int | None = None
    premium_daily: int = 300
    premium_monthly: int | None = None
    anonymous_daily: int = 15
    total_daily: int = 900


@dataclass(frozen=True)
class Catalog:
    providers: tuple
    models: tuple
    routes: dict
    settings: AppSettings

    def provider(self, slug: str) -> Provider | None:
        return next((p for p in self.providers if p.slug == slug), None)

    def usable(self) -> list:
        """Models that are switched on, by provider priority."""
        order = {p.id: i for i, p in enumerate(self.providers)}
        ready = [m for m in self.models if m.enabled and m.provider.enabled and m.provider.keys]
        return sorted(ready, key=lambda m: order[m.provider.id])

    def chain(self, feature: str) -> list:
        """The models to try for a feature: the chosen ones first, then the others as a last resort."""
        route = self.routes.get(feature, ())
        models = self.usable()
        chosen = sorted((m for m in models if m.id in route), key=lambda m: route.index(m.id))
        if not self.settings.auto_fallback:
            return (chosen or models)[:1]
        return chosen + [m for m in models if m.id not in route]


def _names(text: str) -> list:
    return list(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))


def built_in(settings) -> list:
    """(slug, name, kind, address, key, model names) of the providers the server's settings know."""
    return [
        ("groq", "Groq", "openai", settings.groq_base_url, settings.groq_api_key,
         _names(f"{settings.groq_model},{settings.groq_fallback_models}")),
        ("gemini", "Google Gemini", "gemini", settings.gemini_base_url, settings.gemini_api_key,
         _names(settings.gemini_text_models)),
        ("openrouter", "OpenRouter", "openai", settings.openrouter_base_url, settings.openrouter_api_key,
         _names(settings.openrouter_models)),
    ]


def _default_route(settings, feature: str, names: list) -> list:
    order = ORDERS[FEATURES[feature].order]
    # A main model chosen with GROQ_MODEL still goes first.
    first = [settings.groq_model] if settings.groq_model not in order else []
    return [name for name in (*first, *order) if name in names]


def _app_settings(settings, row: dict | None = None) -> AppSettings:
    values = {k: v for k, v in (row or {}).items() if k in AppSettings.__dataclass_fields__ and v is not None}
    values["disabled_features"] = tuple(values.get("disabled_features", ()))
    for name, default in (("free_daily", settings.daily_limit_user),
                          ("anonymous_daily", settings.daily_limit_anonymous),
                          ("total_daily", settings.daily_limit_total)):
        values.setdefault(name, default)
    return AppSettings(**values)


def from_settings(settings) -> Catalog:
    providers, models = [], []
    for slug, name, kind, url, key, names in built_in(settings):
        provider = Provider(slug, slug, name, kind, url, (Key("env", key),) if key else ())
        providers.append(provider)
        models += [Model(n, provider, n) for n in names]
    names = [m.name for m in models]
    routes = {feature: _default_route(settings, feature, names) for feature in FEATURES}
    return Catalog(tuple(providers), tuple(models), routes, _app_settings(settings))


class CatalogStore:
    """Reads the catalog from the database, keeping it for a few seconds."""

    SECONDS = 15

    def __init__(self, settings, db=None, vault: Vault | None = None):
        self.settings, self.db = settings, db
        self.vault = vault or Vault(settings.admin_encryption_key)
        self._lock = threading.Lock()
        self._value, self._until = (from_settings(settings), float("inf")) if db is None else (None, 0)

    def get(self) -> Catalog:
        if time.monotonic() < self._until:
            return self._value
        with self._lock:
            if time.monotonic() >= self._until:
                try:
                    self._value = self._load()
                except Exception as error:
                    # Students keep working on the last known setup.
                    log.error("Could not read the AI setup from the database: %s",
                              getattr(error, "message", type(error).__name__))
                    self._value = self._value or from_settings(self.settings)
                self._until = time.monotonic() + self.SECONDS
            return self._value

    def refresh(self) -> None:
        """Call after a change, so that it applies to the next request."""
        self._until = 0

    def raw(self) -> dict:
        """The rows themselves, for the admin panel. Holds encrypted keys, so never send it as it is."""
        data = self.db.rpc("ai_catalog", {}).execute().data
        if not data["providers"]:
            self._seed()
            data = self.db.rpc("ai_catalog", {}).execute().data
        return data

    def _load(self) -> Catalog:
        data = self.raw()
        built = {slug: (url, key) for slug, _, _, url, key, _ in built_in(self.settings)}
        keys = {}
        for row in data["keys"]:
            secret = self.vault.open(row["secret"], row["id"]) if row["enabled"] else None
            if secret:
                keys.setdefault(row["provider_id"], []).append(Key(row["id"], secret))
            elif row["enabled"]:
                log.error("A saved API key cannot be read. ADMIN_ENCRYPTION_KEY may have changed.")
        providers = {}
        for row in data["providers"]:
            url, env_key = built.get(row["slug"], (row["base_url"], ""))
            own = keys.get(row["id"], [])
            if env_key and row["use_env_key"]:
                own = [*own, Key("env", env_key)]
            providers[row["id"]] = Provider(
                row["id"], row["slug"], row["name"], row["kind"], url, tuple(own), row["enabled"], row["priority"],
                row["requests_per_minute"], row["requests_per_day"], row["tokens_per_day"])
        models = tuple(Model(row["id"], providers[row["provider_id"]], row["name"], row["enabled"], row["paid"],
                             float(row["input_price"]), float(row["output_price"])) for row in data["models"])
        return Catalog(tuple(providers.values()), models, data["routes"], _app_settings(self.settings, data["settings"]))

    def _seed(self) -> None:
        """Fill the empty tables from the server's settings, the first time only."""
        try:
            rows = self.db.table("ai_providers").insert([
                {"slug": slug, "name": name, "kind": kind, "priority": (i + 1) * 10}
                for i, (slug, name, kind, *_) in enumerate(built_in(self.settings))]).execute().data
        except APIError as error:
            if error.code == "23505":  # another worker is doing it
                return
            raise
        ids = {row["slug"]: row["id"] for row in rows}
        models = self.db.table("ai_models").insert([
            {"provider_id": ids[slug], "name": name}
            for slug, *_, names in built_in(self.settings) for name in names]).execute().data
        by_name = {row["name"]: row["id"] for row in models}
        self.db.table("ai_routes").upsert([
            {"feature": feature, "model_ids": [by_name[n] for n in _default_route(self.settings, feature, list(by_name))]}
            for feature in FEATURES]).execute()
