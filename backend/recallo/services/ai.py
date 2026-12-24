"""Thin clients for text (Groq, then Gemini, then OpenRouter) and embeddings (Gemini)."""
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
ALL_LIMITED = "All of Recallo's free AI models have reached their limits. Please try again {when}."
ALL_DOWN = "None of Recallo's free AI models is answering right now. Please try again in a few minutes."
KEY_REJECTED = "The AI service rejected Recallo's API key. The site owner needs to replace it."


class Busy(ApiError):
    """The free limit is used up for the moment. `retry_after` is how many seconds to wait."""

    def __init__(self, retry_after: float = 30, message: str = BUSY):
        super().__init__(message, 503)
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
            raise ApiError(KEY_REJECTED, 503)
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


# Which model each kind of task tries first, best first. Measured in December 2026 on the app's own
# prompts and a few calculation questions; revisit when the free models change. A configured model
# that is not listed (OpenRouter's) comes last.
ROUTES = {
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


class ModelFailed(Exception):
    """One model could not answer, so the next one should be tried."""

    def __init__(self, status: int, wait: float = 0):
        super().__init__(status)
        self.status = status
        self.wait = wait


def _send(url: str, headers: dict, payload: dict) -> dict:
    """One request to one model."""
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as error:
        log.warning("AI request failed: %s", type(error).__name__)
        raise ModelFailed(0) from error
    if response.ok:
        return response.json()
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
    raise ModelFailed(status, wait)


class OpenAIModel:
    """Groq and OpenRouter share this request format."""

    def __init__(self, provider: str, base_url: str, key: str, model: str):
        self.provider, self.model = provider, model
        self.url = f"{base_url}/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}"}

    def answer(self, messages: list, json_mode: bool, max_tokens: int) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": 0.3}
        payload["max_completion_tokens" if self.provider == "groq" else "max_tokens"] = max_tokens
        if "gpt-oss" in self.model and self.provider == "groq":
            payload["reasoning_effort"] = "low"
        if "qwen" in self.model and self.provider == "groq":
            payload["reasoning_format"] = "hidden"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _send(self.url, self.headers, payload)
        try:
            return data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            return ""  # OpenRouter can report an error inside a successful response.


class GeminiModel:
    provider = "gemini"

    def __init__(self, base_url: str, key: str, model: str):
        self.model = model
        self.url = f"{base_url}/models/{model}:generateContent"
        self.headers = {"x-goog-api-key": key}

    def answer(self, messages: list, json_mode: bool, max_tokens: int) -> str:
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
        data = _send(self.url, self.headers, payload)
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError):
            return ""
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _names(text: str) -> list:
    return [name.strip() for name in text.split(",") if name.strip()]


class ChatModel:
    """Asks the best free model for the task, and moves on when one is limited or unavailable."""

    BUDGET = 100  # seconds. Stop starting new attempts well before the server's own timeout.

    def __init__(self, settings):
        self.models = [OpenAIModel("groq", settings.groq_base_url, settings.groq_api_key, name)
                       for name in [settings.groq_model, *_names(settings.groq_fallback_models)]]
        self.models += [GeminiModel(settings.gemini_base_url, settings.gemini_api_key, name)
                        for name in _names(settings.gemini_text_models)]
        if settings.openrouter_api_key:
            self.models += [OpenAIModel("openrouter", settings.openrouter_base_url,
                                        settings.openrouter_api_key, name)
                            for name in _names(settings.openrouter_models)]
        self.resting = {}  # model -> when its limit should have cleared

    def chain(self, task: str) -> list:
        """The configured models in the order to try them for this task."""
        route = ROUTES[task]

        def rank(model):
            if model.model in route:
                return route.index(model.model)
            # A main model chosen with GROQ_MODEL still goes first.
            return -1 if model is self.models[0] else len(route)

        return sorted(self.models, key=rank)

    def complete(self, messages: list, *, json_mode: bool = False, max_tokens: int = 2048,
                 task: str = "answer") -> str:
        chain = self.chain(task)
        deadline = time.monotonic() + self.BUDGET
        for final in (False, True):
            limited, waits, rejected, down = [], [], set(), False
            for model in chain:
                rest = self.resting.get(model, 0) - time.monotonic()
                if rest > 0:
                    limited.append(rest)
                    continue
                if model.provider in rejected:
                    continue
                if time.monotonic() > deadline:
                    break
                try:
                    text = model.answer(messages, json_mode, max_tokens).strip()
                except ModelFailed as error:
                    if error.status == 429:
                        wait = error.wait or 30
                        self.resting[model] = time.monotonic() + min(wait, 600)
                        limited.append(wait)
                        waits.append(wait)
                    elif error.status in (401, 403):
                        log.error("The %s API key was rejected", model.provider)
                        rejected.add(model.provider)
                    else:
                        down = True
                        if error.status == 0 or error.status >= 500:
                            waits.append(error.wait or 2)
                    continue
                if text:
                    if model is not chain[0]:
                        log.info("Answered by the fallback model %s", model.model)
                    return text
                down = True
            soonest = min(waits, default=None)
            if final or soonest is None or soonest > 20 or time.monotonic() + soonest > deadline:
                break
            time.sleep(soonest)
            self.resting = {m: t for m, t in self.resting.items() if t > time.monotonic()}

        if limited:
            wait = max(20, min(limited))
            when = "in a minute" if wait <= 60 else f"in about {math.ceil(wait / 60)} minutes"
            raise Busy(wait, ALL_LIMITED.format(when=when))
        if rejected and not down:
            raise ApiError(KEY_REJECTED, 503)
        raise ApiError(ALL_DOWN, 503)

    def ask(self, prompt: str, **kwargs) -> str:
        return self.complete([{"role": "user", "content": prompt}], **kwargs)

    def ask_json(self, system: str, prompt: str, *, max_tokens: int = 4096, task: str = "structured") -> dict:
        """Ask for a JSON object, trying again if the reply cannot be read."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for _ in range(3):
            try:
                value = json.loads(self.complete(messages, json_mode=True, max_tokens=max_tokens, task=task))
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
