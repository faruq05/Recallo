"""All settings, read once from environment variables (or backend/.env)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_service_key: str
    groq_api_key: str
    gemini_api_key: str
    allowed_origins: tuple = ("http://localhost:5173",)
    app_url: str = "http://localhost:5173"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    # Tried in this order after groq_model when it is limited or unavailable. Comma separated.
    groq_fallback_models: str = "openai/gpt-oss-20b,qwen/qwen3.8-27b"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_text_models: str = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_models: str = "openrouter/free"
    embedding_model: str = "gemini-embedding-001"
    youtube_api_key: str = ""
    youtube_base_url: str = "https://www.googleapis.com/youtube/v3"
    resend_api_key: str = ""
    brevo_api_key: str = ""
    mail_from: str = ""
    gmail_user: str = ""
    gmail_app_password: str = ""
    # Any mail provider with SMTP, such as a personal webmail. Port 465 uses SSL, anything else STARTTLS.
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    cron_secret: str = ""
    max_upload_bytes: int = 5 * 1024 * 1024
    daily_limit_user: int = 80
    daily_limit_anonymous: int = 15
    daily_limit_total: int = 900
    trusted_proxies: int = 0
    # The admin panel: the code that creates the first administrator, and the secret that API keys
    # added in the panel are encrypted with.
    admin_setup_code: str = ""
    admin_encryption_key: str = ""
    # Only for local models such as Ollama. Never on a public server.
    allow_local_ai_urls: bool = False
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Settings":
        if env is None:
            load_dotenv(ENV_FILE)
            env = os.environ

        required = ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")
        missing = [name for name in required if not env.get(name)]
        if missing:
            raise ConfigError(
                f"Missing settings: {', '.join(missing)}. "
                "Copy backend/.env.example to backend/.env and fill them in."
            )

        defaults = cls.__dataclass_fields__
        values = {
            "supabase_url": env["SUPABASE_URL"].rstrip("/"),
            "supabase_service_key": env["SUPABASE_SERVICE_ROLE_KEY"],
            "groq_api_key": env["GROQ_API_KEY"],
            "gemini_api_key": env["GEMINI_API_KEY"],
        }
        for name, field in defaults.items():
            raw = env.get(name.upper())
            if name in values or not raw:
                continue
            if name == "allowed_origins":
                values[name] = tuple(o.strip().rstrip("/") for o in raw.split(",") if o.strip())
            elif isinstance(field.default, bool):
                values[name] = raw.strip().lower() in ("1", "true", "yes")
            elif isinstance(field.default, int):
                values[name] = int(raw)
            else:
                values[name] = raw
        return cls(**values)
