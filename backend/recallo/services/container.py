"""The outside services the app depends on, created once and passed around."""
from dataclasses import dataclass

from supabase import ClientOptions, create_client

from ..config import Settings
from .ai import ChatModel, Embedder
from .mail import Mailer


@dataclass
class Services:
    settings: Settings
    db: object
    llm: ChatModel
    embedder: Embedder
    mailer: Mailer

    @classmethod
    def build(cls, settings: Settings) -> "Services":
        db = create_client(
            settings.supabase_url,
            settings.supabase_service_key,
            options=ClientOptions(auto_refresh_token=False, persist_session=False),
        )
        return cls(settings, db, ChatModel(settings), Embedder(settings), Mailer(settings))
