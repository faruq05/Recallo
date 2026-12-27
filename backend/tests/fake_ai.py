"""A stand-in for Groq and Gemini, so tests and local try-outs need no keys or quota.

Run it on its own with `python tests/fake_ai.py 8099`, then set GROQ_BASE_URL and
GEMINI_BASE_URL to http://127.0.0.1:8099.
"""
import hashlib
import itertools
import json
import re
import sys
import threading
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

counter = itertools.count(1)
requests_seen: list = []
keys_seen = []
videos: dict = {}
# Models that answer with a quota error, for trying out the fallback.
# From the command line: python tests/fake_ai.py 8099 openai/gpt-oss-120b
limited: set = set()


def fake_video(video_id: str) -> dict:
    """Five results per search. The fifth is a short clip, and later ones are more popular."""
    query, n = videos[video_id]
    return {"id": video_id,
            "snippet": {"title": f"{query} &amp; lesson {n}", "channelTitle": "Sample channel",
                        "description": f"{query} worked through step by step."},
            "contentDetails": {"duration": "PT45S" if n == 5 else "PT1H2M3S" if n == 4 else f"PT{n * 7}M5S"},
            "statistics": {"viewCount": str(n * 10_000), "likeCount": str(n * 400)}}


def embed(text: str) -> list:
    vector = [0.0] * 768
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 768] += 1.0
    vector[0] += 0.001
    return vector


def research(system: str, prompt: str) -> dict:
    cite = "[P1 p.1] [P9 p.3] [P1 p.999]"
    if '"overview"' in system:
        return {"overview": f"Both study the area {cite}."}
    if '"cells"' in system:
        return {"cells": [{"paper": n, "text": f"Cell for paper {n} [P{n} p.1]"} for n in (1, 2, 3)]}
    if '"similarities"' in system:
        return {key: f"{key} text {cite}" for key in
                ("similarities", "differences", "common_findings", "conflicting_findings",
                 "methodological_differences", "numerical_results", "overall")}
    if '"gaps"' in system:
        return {"summary": f"Two gaps {cite}", "gaps": [
            {"title": "Grounded gap", "evidence_type": "supported", "explanation": "Why.",
             "evidence": f"Limit {cite}", "strength": "strong", "difficulty": "Intermediate"},
            {"title": "Unfounded gap", "evidence_type": "supported", "explanation": "Why.",
             "evidence": "No citation at all [P7 p.2]", "strength": "Strong"}]}
    if '"topics"' in system:
        return {"topics": [{"title": f"Topic {n}", "problem": "P", "objectives": ["a", "b"],
                            "supporting": cite, "difficulty": "Beginner", "duration": "3 months"}
                           for n in (1, 2, 3)]}
    if '"sections"' in system:
        keys = re.findall(r'"(\w+)": ""', system)
        return {"sections": {key: f"Plan for {key} {cite}" for key in keys}, "workflow": ["Collect", "Train", "Test"]}
    return {"markdown": "A rewritten section [P1 p.1]."}


def answer(body: dict) -> str:
    system = body["messages"][0]["content"]
    prompt = body["messages"][-1]["content"]
    if "exam questions from study material" in system:
        count = int(re.search(r"Write (\d+) (?:easy|medium|hard)", prompt).group(1))
        questions = []
        for _ in range(count):
            n = next(counter)
            questions.append({"question": f"Sample question {n}?", "answer": "A", "explanation": f"Because {n}.",
                              "options": {"A": f"Right {n}", "B": f"Wrong {n}x", "C": f"Wrong {n}y",
                                          "D": f"Wrong {n}z"}})
        return json.dumps({"questions": questions})
    if "label study material" in system:
        sections = re.findall(r"### Section (\d+)\n(?:#[^\n]*\n\s*)*(\S+(?: \S+){0,3})", prompt)
        return json.dumps({"topics": [{"section": int(n), "title": words.strip(".,")[:40],
                                       "summary": f"About {words}."} for n, words in sections]})
    if "study search plan" in system:
        concepts = [{"section": int(n), "name": f"{title} {part}"[:80], "keywords": title.lower().split()[:3],
                     "level": "introductory", "query": f"{title} {part} explained"}
                    for n, title in re.findall(r"### Section (\d+): (.+)", prompt) for part in ("basics", "practice")]
        return json.dumps({"concepts": concepts})
    if "study plans as mind maps" in system:
        nodes = []
        for n in range(1, 5):
            for level, name in ((1, f"Part {n}"), (2, f"Idea {n}.1"), (2, f"Idea {n}.2"),
                                (3, f"Detail {n}.2.1"), (3, f"Detail {n}.2.2")):
                nodes.append({"level": level, "title": name, "note": f"Learn about {name}.", "minutes": 20})
        return json.dumps({"title": "Sample study plan", "nodes": nodes})
    if "extract research notes" in system:
        page = int(re.search(r"\[Page (\d+)\]", prompt).group(1))
        words = " ".join(prompt.split("\n")[1].split()[:6])
        found = {key: [{"text": f"{key.replace('_', ' ').title()} of {words}", "page": page}] for key in
                 ("abstract_summary", "research_problem", "objectives", "methodology", "dataset", "algorithms",
                  "evaluation_metrics", "results", "key_findings", "strengths", "limitations", "research_gap",
                  "future_work", "conclusion")}
        # A page the model was never shown: the backend must drop it.
        found["results"].append({"text": "Made up result", "page": 999})
        return json.dumps({"title": words.title(), "authors": ["A. Author", "B. Writer"], "year": "2024", **found})
    if "careful research assistant" in system:
        return json.dumps(research(system, prompt))
    if "revision flashcards" in system:
        return json.dumps({"flashcards": [{"core_concept": "Sample concept", "key_theory": "Sample theory",
                                           "common_mistake": "Sample mistake"}]})
    if "title of 3 to 6 words" in prompt:
        return "Sample chat title"
    turns = sum(1 for m in body["messages"] if m["role"] == "user")
    return f"**Sample answer** (turn {turns}) to: {prompt[:80]}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        """Stand-ins for the providers' model lists and the YouTube search API."""
        path = urlparse(self.path).path
        if path in ("/models", "/key"):
            if self._rejected():
                return
            names = ["fake/model-a", "fake/model-b"]
            self._reply(200, {"data": {"limit_remaining": 4.5}} if path == "/key" else {
                "data": [{"id": n} for n in names],
                "models": [{"name": "models/gemini-fake", "supportedGenerationMethods": ["generateContent"]}]})
            return
        query = parse_qs(urlparse(self.path).query)
        requests_seen.append(query)
        if query["key"] == ["spent"]:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if urlparse(self.path).path.endswith("/videos"):
            items = [fake_video(video_id) for video_id in query["id"][0].split(",")]
        else:
            key = hashlib.md5(query["q"][0].encode()).hexdigest()[:8]
            videos.update({f"{key}{n:03d}": (query["q"][0], n) for n in range(1, 6)})
            items = [{"id": {"videoId": f"{key}{n:03d}"}} for n in range(1, 6)]
        data = json.dumps({"items": items}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _reply(self, status, value, headers=()):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, text in headers:
            self.send_header(name, text)
        self.end_headers()
        self.wfile.write(data)

    def _rejected(self):
        """Keys that start with "bad" are refused."""
        key = self.headers.get("x-goog-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
        keys_seen.append(key)
        if key.startswith("bad"):
            self._reply(401, {"error": {"message": "Invalid API Key", "code": "invalid_api_key"}})
        return key.startswith("bad")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests_seen.append(body)
        if self._rejected():
            return
        limits = []
        gemini = re.search(r"/models/([^/:]+):generateContent$", self.path)
        model = gemini.group(1) if gemini else body.get("model")
        if model in limited:
            data = json.dumps({"error": {"message": f"Quota exceeded for {model}", "code": 429}}).encode()
            self.send_response(429)
            self.send_header("Retry-After", "120")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if gemini:
            system = body.get("systemInstruction", {}).get("parts", [{"text": ""}])[0]["text"]
            messages = [{"role": "system", "content": system}] if system else []
            messages += [{"role": "assistant" if c["role"] == "model" else "user",
                          "content": c["parts"][0]["text"]} for c in body["contents"]]
            text = answer({"messages": messages})
            reply = {"candidates": [{"content": {"parts": [{"text": text}]}}],
                     "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 5}}
        elif self.path.endswith("/chat/completions"):
            reply = {"choices": [{"message": {"role": "assistant", "content": answer(body)}}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 200}}
            limits = [("x-ratelimit-limit-requests", "100"), ("x-ratelimit-remaining-requests", "60")]
        else:
            reply = {"embeddings": [{"values": embed(r["content"]["parts"][0]["text"])} for r in body["requests"]]}
        self._reply(200, reply, limits)

    def log_message(self, *args):
        pass


def start(port: int = 0) -> str:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":
    limited.update(sys.argv[2:])
    print(start(int(sys.argv[1]) if len(sys.argv) > 1 else 8099), flush=True)
    threading.Event().wait()
