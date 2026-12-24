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


def embed(text: str) -> list:
    vector = [0.0] * 768
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 768] += 1.0
    vector[0] += 0.001
    return vector


def answer(body: dict) -> str:
    system = body["messages"][0]["content"]
    prompt = body["messages"][-1]["content"]
    if "exam questions from study material" in system:
        count = int(re.search(r"Write (\d+) challenging", prompt).group(1))
        questions = []
        for _ in range(count):
            n = next(counter)
            questions.append({"question": f"Sample question {n}?", "answer": "A", "explanation": f"Because {n}.",
                              "options": {"A": f"Right {n}", "B": f"Wrong {n}x", "C": f"Wrong {n}y",
                                          "D": f"Wrong {n}z"}})
        return json.dumps({"questions": questions})
    if "label study material" in system:
        sections = re.findall(r"### Section (\d+)\n\s*(\S+(?: \S+){0,3})", prompt)
        return json.dumps({"topics": [{"section": int(n), "title": words.strip(".,")[:40],
                                       "summary": f"About {words}."} for n, words in sections]})
    if "study plans as mind maps" in system:
        nodes = []
        for n in range(1, 5):
            for level, name in ((1, f"Part {n}"), (2, f"Idea {n}.1"), (2, f"Idea {n}.2"),
                                (3, f"Detail {n}.2.1"), (3, f"Detail {n}.2.2")):
                nodes.append({"level": level, "title": name, "note": f"Learn about {name}.", "minutes": 20})
        return json.dumps({"title": "Sample study plan", "nodes": nodes})
    if "revision flashcards" in system:
        return json.dumps({"flashcards": [{"core_concept": "Sample concept", "key_theory": "Sample theory",
                                           "common_mistake": "Sample mistake"}]})
    if "title of 3 to 6 words" in prompt:
        return "Sample chat title"
    turns = sum(1 for m in body["messages"] if m["role"] == "user")
    return f"**Sample answer** (turn {turns}) to: {prompt[:80]}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        """A stand-in for the YouTube search API."""
        query = parse_qs(urlparse(self.path).query)
        requests_seen.append(query)
        if query["key"] == ["spent"]:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = json.dumps({"items": [
            {"id": {"videoId": f"video{n}abcde"}, "snippet": {
                "title": f"Lesson {n} &amp; more", "channelTitle": "Sample channel"}}
            for n in range(1, 4)]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests_seen.append(body)
        if self.path.endswith("/chat/completions"):
            reply = {"choices": [{"message": {"role": "assistant", "content": answer(body)}}]}
        else:
            reply = {"embeddings": [{"values": embed(r["content"]["parts"][0]["text"])} for r in body["requests"]]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def start(port: int = 0) -> str:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":
    print(start(int(sys.argv[1]) if len(sys.argv) > 1 else 8099), flush=True)
    threading.Event().wait()
