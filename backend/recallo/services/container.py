"""The outside services the app depends on, created once and passed around."""
from dataclasses import dataclass

from supabase import ClientOptions, create_client

from ..config import Settings
from .access import Accounts
from .ai import ChatModel, Embedder
from .catalog import CatalogStore
from .mail import Mailer
from .usage import Meter


@dataclass
class Services:
    settings: Settings
    db: object
    llm: ChatModel
    embedder: Embedder
    mailer: Mailer
    catalog: CatalogStore
    meter: Meter
    accounts: Accounts

    @classmethod
    def build(cls, settings: Settings) -> "Services":
        db = create_client(
            settings.supabase_url,
            settings.supabase_service_key,
            options=ClientOptions(auto_refresh_token=False, persist_session=False),
        )
        catalog, meter = CatalogStore(settings, db), Meter(db)
        return cls(settings, db, ChatModel(catalog, meter), Embedder(settings, catalog, meter), Mailer(settings),
                   catalog, meter, Accounts(db))
