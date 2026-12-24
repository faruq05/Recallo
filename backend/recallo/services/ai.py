"""Asks AI models for text, moving to the next one when a model fails, and Gemini for embeddings."""
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import requests

from ..errors import ApiError
from .catalog import Model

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
ALL_LIMITED = "All of Recallo's AI models have reached their limits. Please try again {when}."
ALL_DOWN = "None of Recallo's AI models is answering right now. Please try again in a few minutes."
KEY_REJECTED = "The AI service rejected Recallo's API key. The site owner needs to replace it."
NO_EMBEDDINGS = "Recallo cannot read documents right now. Please try again later."


class Busy(ApiError):
    """The free limit is used up for the moment. `retry_after` is how many seconds to wait."""

    def __init__(self, retry_after: float = 30, message: str = BUSY):
        super().__init__(message, 503)
        self.retry_after = max(1, min(int(retry_after) + 1, 3600))


class UnreadableReply(ApiError):
    """The model did not produce valid JSON. Groq reports this as a 400."""

    def __init__(self):
        super().__init__("The AI reply could not be read. Please try again.", 502)


class KeyRejected(ApiError):
    def __init__(self):
        super().__init__(KEY_REJECTED, 503)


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
        # Gemini reports a bad key as a 400.
        if status in (401, 403) or (status == 400 and "api key" in _error_text(response).lower()):
            log.error("AI provider rejected the API key with status %s: %s", status, _error_text(response))
            raise KeyRejected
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


class ModelFailed(Exception):
    """One model could not answer, so the next one should be tried."""

    def __init__(self, status: int, wait: float = 0, text: str = "", quota: dict | None = None):
        super().__init__(status)
        self.status = status
        self.wait = wait
        self.text = text
        self.quota = quota


@dataclass
class Reply:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    quota: dict | None = None


def _quota(headers) -> dict | None:
    """The limits a provider reports with each answer. Groq counts requests by day and tokens by minute."""
    found = {}
    for name in ("limit-requests", "remaining-requests", "limit-tokens", "remaining-tokens"):
        try:
            found[name.replace("-", "_")] = int(float(headers.get(f"x-ratelimit-{name}", "")))
        except ValueError:
            pass
    if not found:
        return None
    return {**found, "reset_requests": headers.get("x-ratelimit-reset-requests", ""),
            "seen_at": datetime.now(timezone.utc).isoformat()}


def _send(url: str, headers: dict, payload: dict, timeout: int = 60) -> tuple:
    """One request to one model. Returns the reply and the limits that came with it."""
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout, allow_redirects=False)
    except requests.RequestException as error:
        log.warning("AI request failed: %s", type(error).__name__)
        raise ModelFailed(0, text=type(error).__name__) from error
    quota = _quota(response.headers)
    if response.status_code == 200:
        try:
            return response.json(), quota
        except ValueError as error:
            raise ModelFailed(502, text="The reply was not JSON", quota=quota) from error
    status = response.status_code
    if status == 400 and _error_code(response) == "json_validate_failed":
        raise UnreadableReply
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = 0
    text = _error_text(response)
    log.warning("AI model %s answered %s: %s", payload.get("model") or url.rsplit("/", 1)[-1], status, text)
    # Gemini reports a bad key as a 400.
    if status == 400 and "api key" in text.lower():
        status = 401
    raise ModelFailed(status, wait, text, quota)


def _count(value) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def _ask_openai(provider, key: str, model: str, messages: list, json_mode: bool, max_tokens: int, timeout: int) -> Reply:
    """Groq, OpenRouter and most other providers share this request format."""
    groq, openai = provider.slug == "groq", "//api.openai.com/" in provider.base_url
    payload = {"model": model, "messages": messages}
    payload["max_completion_tokens" if groq or openai else "max_tokens"] = max_tokens
    if not openai:  # its reasoning models refuse a temperature
        payload["temperature"] = 0.3
    if groq and "gpt-oss" in model:
        payload["reasoning_effort"] = "low"
    if groq and "qwen" in model:
        payload["reasoning_format"] = "hidden"
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data, quota = _send(f"{provider.base_url}/chat/completions", {"Authorization": f"Bearer {key}"}, payload, timeout)
    try:
        text = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        text = ""  # OpenRouter can report an error inside a successful response.
    usage = (data.get("usage") if isinstance(data, dict) else None) or {}
    return Reply(text, _count(usage.get("prompt_tokens")), _count(usage.get("completion_tokens")), quota)


def _ask_gemini(provider, key: str, model: str, messages: list, json_mode: bool, max_tokens: int, timeout: int) -> Reply:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    payload = {
        "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                      "parts": [{"text": m["content"]}]} for m in messages if m["role"] != "system"],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens},
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    data, quota = _send(f"{provider.base_url}/models/{model}:generateContent", {"x-goog-api-key": key}, payload, timeout)
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        parts = []
    usage = (data.get("usageMetadata") if isinstance(data, dict) else None) or {}
    return Reply("".join(p.get("text", "") for p in parts if not p.get("thought")), _count(usage.get("promptTokenCount")),
                 _count(usage.get("candidatesTokenCount")) + _count(usage.get("thoughtsTokenCount")), quota)


def ask_model(model, key: str, messages: list, *, json_mode: bool = False, max_tokens: int = 2048,
              timeout: int = 60) -> Reply:
    """One question to one model with one key. Also used by the admin panel's connection test."""
    ask = _ask_gemini if model.provider.kind == "gemini" else _ask_openai
    return ask(model.provider, key, model.name, messages, json_mode, max_tokens, timeout)


class ChatModel:
    """Asks the best model for the feature, and moves on when one is limited or unavailable."""

    BUDGET = 100  # seconds. Stop starting new attempts well before the server's own timeout.

    def __init__(self, store, meter):
        self.store, self.meter = store, meter
        self.resting = {}  # (model ID, key ID) -> when its limit should have cleared

    def complete(self, messages: list, *, json_mode: bool = False, max_tokens: int = 2048,
                 feature: str = "chat") -> str:
        catalog = self.store.get()
        # Models left out by a limit an admin set come back with the wait until they may be used.
        chain, held = self.meter.allowed(catalog, catalog.chain(feature))
        deadline = time.monotonic() + self.BUDGET
        for final in (False, True):
            limited, waits, rejected, down = list(held), [], set(), False
            for model, key in [(m, k) for m in chain for k in m.provider.keys]:
                rest = self.resting.get((model.id, key.id), 0) - time.monotonic()
                if rest > 0:
                    limited.append(rest)
                    continue
                if (model.provider.id, key.id) in rejected:
                    continue
                if time.monotonic() > deadline:
                    break
                started = time.monotonic()
                try:
                    reply = ask_model(model, key.secret, messages, json_mode=json_mode, max_tokens=max_tokens)
                except UnreadableReply:
                    self.meter.record(feature, model, started, status="error", http=400, error="Unreadable JSON")
                    raise
                except ModelFailed as error:
                    kind = {429: "limited", 401: "rejected", 403: "rejected"}.get(error.status, "error")
                    self.meter.record(feature, model, started, status=kind, http=error.status, error=error.text,
                                      quota=error.quota)
                    if kind == "limited":
                        wait = error.wait or 30
                        self.resting[model.id, key.id] = time.monotonic() + min(wait, 600)
                        limited.append(wait)
                        waits.append(wait)
                    elif kind == "rejected":
                        log.error("The %s API key was rejected", model.provider.slug)
                        rejected.add((model.provider.id, key.id))
                    else:
                        down = True
                        if error.status == 0 or error.status >= 500:
                            waits.append(error.wait or 2)
                    continue
                text = reply.text.strip()
                self.meter.record(feature, model, started, tokens_in=reply.tokens_in, tokens_out=reply.tokens_out,
                                  quota=reply.quota, status="ok" if text else "error", http=200,
                                  error="" if text else "Empty answer")
                if text:
                    if model is not chain[0]:
                        log.info("Answered by the fallback model %s", model.name)
                    return text
                down = True
            soonest = min(waits, default=None)
            if final or soonest is None or soonest > 20 or time.monotonic() + soonest > deadline:
                break
            time.sleep(soonest)
            self.resting = {m: t for m, t in list(self.resting.items()) if t > time.monotonic()}

        if limited:
            wait = max(20, min(limited))
            when = "in a minute" if wait <= 60 else f"in about {math.ceil(wait / 60)} minutes" if wait < 5400 \
                else f"in about {round(wait / 3600)} hours"
            raise Busy(wait, ALL_LIMITED.format(when=when))
        if rejected and not down:
            raise ApiError(KEY_REJECTED, 503)
        raise ApiError(ALL_DOWN, 503)

    def ask(self, prompt: str, **kwargs) -> str:
        return self.complete([{"role": "user", "content": prompt}], **kwargs)

    def ask_json(self, system: str, prompt: str, *, feature: str, max_tokens: int = 4096) -> dict:
        """Ask for a JSON object, trying again if the reply cannot be read."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for _ in range(3):
            try:
                value = json.loads(self.complete(messages, json_mode=True, max_tokens=max_tokens, feature=feature))
                if isinstance(value, dict):
                    return value
            except (json.JSONDecodeError, UnreadableReply):
                log.warning("AI reply was not valid JSON")
        raise UnreadableReply


class Embedder:
    """Turns text into vectors, always with one Gemini model: vectors from another would not match the
    ones already saved."""

    DIMENSIONS = 768
    BATCH = 100

    def __init__(self, settings, store, meter):
        self.name, self.store, self.meter = settings.embedding_model, store, meter

    def embed(self, texts: list, task: str = "RETRIEVAL_DOCUMENT") -> list:
        gemini = self.store.get().provider("gemini")
        if not gemini or not gemini.enabled or not gemini.keys:
            raise ApiError(NO_EMBEDDINGS, 503)
        vectors = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start:start + self.BATCH]
            data = self._send(gemini, {"requests": [
                {
                    "model": f"models/{self.name}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task,
                    "outputDimensionality": self.DIMENSIONS,
                }
                for text in batch
            ]}, sum(map(len, batch)) // 4)
            vectors.extend(_normalise(item["values"]) for item in data["embeddings"])
        return vectors

    def _send(self, gemini, payload: dict, tokens: int) -> dict:
        model = Model("", gemini, self.name)
        for number, key in enumerate(gemini.keys, 1):
            started = time.monotonic()
            try:
                data = _post(f"{gemini.base_url}/models/{self.name}:batchEmbedContents",
                             {"x-goog-api-key": key.secret}, payload)
            except ApiError as error:
                rejected, limited = isinstance(error, KeyRejected), isinstance(error, Busy)
                self.meter.record("embeddings", model, started, error=error.message,
                                  status="rejected" if rejected else "limited" if limited else "error")
                if number < len(gemini.keys) and (rejected or limited):
                    continue
                raise
            self.meter.record("embeddings", model, started, status="ok", http=200, tokens_in=tokens)
            return data

    def embed_query(self, text: str) -> list:
        return self.embed([text], "RETRIEVAL_QUERY")[0]


def _normalise(vector: list) -> list:
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector]
