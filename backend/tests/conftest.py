"""API tests run against a real local Supabase (`supabase start`) and a fake AI server."""
import io
import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_ai  # noqa: E402
from pdf_factory import make_pdf  # noqa: E402
from recallo import create_app  # noqa: E402
from recallo.config import Settings  # noqa: E402

SUPABASE_URL = os.getenv("TEST_SUPABASE_URL")
ANON_KEY = os.getenv("TEST_SUPABASE_ANON_KEY")
SERVICE_KEY = os.getenv("TEST_SUPABASE_SERVICE_KEY")


@pytest.fixture(scope="session")
def ai_url():
    return fake_ai.start()


@pytest.fixture(scope="session")
def settings(ai_url):
    if not (SUPABASE_URL and ANON_KEY and SERVICE_KEY):
        if os.getenv("CI"):
            pytest.fail("CI must set the TEST_SUPABASE_* variables")
        pytest.skip("Set TEST_SUPABASE_URL, TEST_SUPABASE_ANON_KEY and TEST_SUPABASE_SERVICE_KEY")
    return Settings(
        supabase_url=SUPABASE_URL, supabase_service_key=SERVICE_KEY, groq_api_key="test",
        gemini_api_key="test", groq_base_url=ai_url, gemini_base_url=ai_url, cron_secret="cron-test", admin_setup_code="setup-code-for-tests",
        admin_encryption_key="test-only", allow_local_ai_urls=True, openrouter_base_url=ai_url,
        daily_limit_user=1000, daily_limit_anonymous=1000, daily_limit_total=100_000)


@pytest.fixture()
def app(settings):
    return create_app(settings)


@pytest.fixture()
def client(app):
    return app.test_client()


class Person:
    """A signed-up test user, with a browser-like database client for access rule tests."""

    def __init__(self):
        from supabase import create_client

        self.email = f"test-{uuid.uuid4().hex[:10]}@example.com"
        self.db = create_client(SUPABASE_URL, ANON_KEY)
        session = self.db.auth.sign_up({"email": self.email, "password": "test-password-123"}).session
        self.id = session.user.id
        self.headers = {"Authorization": f"Bearer {session.access_token}"}


@pytest.fixture()
def alice(settings):
    return Person()


@pytest.fixture()
def bob(settings):
    return Person()


def pdf_form(*pages, name="notes.pdf", data=None):
    return {"file": (io.BytesIO(data if data is not None else make_pdf(*pages)), name)}


STUDY_PAGES = (
    "Photosynthesis lets plants turn light into chemical energy inside chloroplasts. " * 30,
    "Newtonian mechanics describes forces, momentum and acceleration of moving bodies. " * 30,
)
