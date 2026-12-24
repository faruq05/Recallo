"""The model fallback, against the stand-in server returning quota errors."""
import fake_ai
import pytest
from recallo.config import Settings
from recallo.services import ai
from recallo.services.catalog import FEATURES, ORDERS, CatalogStore
from recallo.services.usage import Meter

GROQ = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
GEMINI = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


@pytest.fixture(scope="module")
def url():
    return fake_ai.start()


@pytest.fixture()
def limit():
    yield fake_ai.limited.update
    fake_ai.limited.clear()


def model(url, **more):
    settings = Settings("http://db", "k", "k", "k", groq_base_url=url, gemini_base_url=url,
                        openrouter_base_url=url, **more)
    return ai.ChatModel(CatalogStore(settings), Meter())


def asked(since):
    return [body.get("model", "gemini") for body in fake_ai.requests_seen[since:]]


@pytest.mark.parametrize("feature", ["chat", "exams", "helpers"])
def test_each_quota_error_moves_to_the_next_model_for_the_feature(url, limit, feature):
    route = ORDERS[FEATURES[feature].order]
    for spent in range(len(route)):
        fake_ai.limited.clear()
        limit(route[:spent])
        before = len(fake_ai.requests_seen)
        assert "Sample answer" in model(url).ask("What is osmosis?", feature=feature)
        expected = ["gemini" if name.startswith("gemini") else name for name in route[:spent + 1]]
        assert asked(before) == expected


def test_every_configured_model_is_in_every_route(url):
    names = sorted(m.name for m in model(url).store.get().models if m.provider.keys)
    assert all(sorted(route) == names for route in ORDERS.values())


def test_openrouter_is_last_and_only_used_with_a_key(url, limit):
    limit(GROQ + GEMINI)
    with pytest.raises(ai.Busy):
        model(url).ask("Hi")
    before = len(fake_ai.requests_seen)
    assert "Sample answer" in model(url, openrouter_api_key="k").ask("Hi")
    assert asked(before)[-1] == "openrouter/free"


def test_a_clear_message_when_every_model_is_limited(url, limit):
    limit(GROQ + GEMINI)
    chat = model(url)
    with pytest.raises(ai.Busy) as error:
        chat.ask("Hi")
    assert "All of Recallo's AI models" in error.value.message
    assert "2 minutes" in error.value.message and error.value.retry_after == 121
    # Limited models are left alone until their wait is over.
    before = len(fake_ai.requests_seen)
    with pytest.raises(ai.Busy):
        chat.ask("Hi")
    assert asked(before) == []


def test_gemini_keeps_the_instructions_history_and_json_reply(url, limit):
    limit(GROQ)
    chat = model(url)
    before = len(fake_ai.requests_seen)
    assert chat.ask_json("You make revision flashcards.", "Osmosis", feature="flashcards")["flashcards"]
    sent = fake_ai.requests_seen[-1]
    assert sent["generationConfig"]["responseMimeType"] == "application/json"
    assert sent["systemInstruction"]["parts"][0]["text"] == "You make revision flashcards."
    history = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
               {"role": "user", "content": "three"}]
    assert "turn 2" in chat.complete(history)
    assert [c["role"] for c in fake_ai.requests_seen[-1]["contents"]] == ["user", "model", "user"]
    assert len(fake_ai.requests_seen) > before
