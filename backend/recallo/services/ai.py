"""Thin clients for Groq (text) and Gemini (embeddings)."""
import json
import logging
import math
import time

import requests

from ..errors import ApiError

log = logging.getLogger(__name__)
# How every answer a student reads should be laid out.
STYLE = (
    "Format the answer in Markdown so it is easy to scan. Start with a direct answer in a sentence or two. "
    "For anything longer, use short ## or ### headings, short paragraphs, and bulleted or numbered lists. "
    "Put key terms in **bold** and use *italics* sparingly. Put code, commands and program output in fenced "
    "code blocks that name the language, and use `backticks` for names inside a sentence. Use a table only "
    "to compare things, with short cells. Keep a simple question's answer short, without headings. "
    "Do not use HTML.")
BUSY = "The AI service is busy or has reached its free limit. Please try again in a minute."


class Busy(ApiError):
    """The free limit is used up for the moment. `retry_after` is how many seconds to wait."""

    def __init__(self, retry_after: float = 30):
        super().__init__(BUSY, 503)
        self.retry_after = max(1, min(int(retry_after) + 1, 3600))


class UnreadableReply(ApiError):
    """The model did not produce valid JSON. Groq reports this as a 400."""

    def __init__(self):
        super().__init__("The AI reply could not be read. Please try again.", 502)


def _error_code(response) -> str:
    try:
        return response.json()["error"]["code"] or ""
    except (ValueError, KeyError, TypeError):
        return ""


def _error_text(response) -> str:
    """The provider's own explanation, such as which limit was hit. It holds no user content."""
    try:
        return str(response.json()["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""


def _post(url: str, headers: dict, payload: dict, timeout: int = 60, attempts: int = 3) -> dict:
    for attempt in range(1, attempts + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as error:
            log.warning("AI request failed: %s", type(error).__name__)
            response = None
        if response is not None and response.ok:
            return response.json()
        status = response.status_code if response is not None else 0
        if status in (401, 403):
            log.error("AI provider rejected the API key with status %s: %s", status, _error_text(response))
            raise ApiError("The AI service rejected Recallo's API key. The site owner needs to replace it.", 503)
        code = _error_code(response) if status == 400 else ""
        if code == "json_validate_failed":
            raise UnreadableReply
        retryable = status == 0 or status == 429 or status >= 500
        try:
            wait = float(response.headers.get("retry-after", "")) if response is not None else 2 ** attempt
        except ValueError:
            wait = 2 ** attempt
        if not retryable or attempt == attempts or wait > 20:
            log.error("AI request gave up with status %s %s: %s", status, code, _error_text(response))
            if status == 429:
                raise Busy(max(wait, 20))
            raise ApiError(BUSY, 503)
        time.sleep(wait)
    raise ApiError(BUSY, 503)


class ChatModel:
    def __init__(self, settings):
        self.url = f"{settings.groq_base_url}/chat/completions"
        self.headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
        self.model = settings.groq_model

    def complete(self, messages: list, *, json_mode: bool = False, max_tokens: int = 2048) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_completion_tokens": max_tokens,
        }
        if "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post(self.url, self.headers, payload)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        if not text:
            raise ApiError("The AI returned an empty answer. Please try again.", 502)
        return text

    def ask(self, prompt: str, **kwargs) -> str:
        return self.complete([{"role": "user", "content": prompt}], **kwargs)

    def ask_json(self, system: str, prompt: str, *, max_tokens: int = 4096) -> dict:
        """Ask for a JSON object, trying again if the reply cannot be read."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for _ in range(3):
            try:
                value = json.loads(self.complete(messages, json_mode=True, max_tokens=max_tokens))
                if isinstance(value, dict):
                    return value
            except (json.JSONDecodeError, UnreadableReply):
                log.warning("AI reply was not valid JSON")
        raise UnreadableReply


class Embedder:
    DIMENSIONS = 768
    BATCH = 100

    def __init__(self, settings):
        self.model = settings.embedding_model
        self.url = f"{settings.gemini_base_url}/models/{self.model}:batchEmbedContents"
        self.headers = {"x-goog-api-key": settings.gemini_api_key}

    def embed(self, texts: list, task: str = "RETRIEVAL_DOCUMENT") -> list:
        vectors = []
        for start in range(0, len(texts), self.BATCH):
            payload = {"requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task,
                    "outputDimensionality": self.DIMENSIONS,
                }
                for text in texts[start:start + self.BATCH]
            ]}
            data = _post(self.url, self.headers, payload)
            vectors.extend(_normalise(item["values"]) for item in data["embeddings"])
        return vectors

    def embed_query(self, text: str) -> list:
        return self.embed([text], "RETRIEVAL_QUERY")[0]


def _normalise(vector: list) -> list:
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector]
