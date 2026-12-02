"""Stand-ins for Ollama: the chat client, and the server's tags and pull API."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    def __init__(self, *replies) -> None:
        """Each reply is a dict (sent as JSON), a raw string, or an exception."""
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return {"message": {"content": content}}

    def prompt(self, index: int = 0) -> str:
        return "\n".join(m["content"] for m in self.calls[index]["messages"])


class FakeSynset:
    def __init__(
        self, names, hypernyms=(), similar=(), lexname="noun.cognition",
        definition="", pos="n",
    ):  # fmt: skip
        self._names, self._hypernyms, self._similar = names, hypernyms, similar
        self._lexname, self._definition, self._pos = lexname, definition, pos

    def name(self):
        return f"{self._names[0]}.{self._pos}.01"

    def pos(self):
        return self._pos

    def definition(self):
        return self._definition

    def lexname(self):
        return self._lexname

    def lemma_names(self):
        return list(self._names)

    def hypernyms(self):
        return list(self._hypernyms)

    def similar_tos(self):
        return list(self._similar)


class FakeWordNet:
    """The part of NLTK's WordNet reader that STAT uses, without the corpus."""

    def __init__(self, entries):
        self.entries = entries  # (lemma, WordNet POS letter) -> synsets

    def all_lemma_names(self):
        return [word for word, _ in self.entries]

    def synsets(self, lemma, pos=None):
        """The entry for the word, else every listed sense that names it."""
        for (word, part), found in self.entries.items():
            if word == lemma and pos in (None, part):
                return list(found)
        listed = [
            other
            for (_, part), found in self.entries.items()
            if pos in (None, part)
            for sense in found
            for other in (sense, *sense.hypernyms(), *sense.similar_tos())
        ]
        return [sense for sense in listed if lemma in sense.lemma_names()]


def use_corpora(monkeypatch, **corpora):
    """Replace STAT's NLTK loader; the corpora that are not given are absent."""
    monkeypatch.setattr("thesis_tool.profiler._corpus", corpora.get)


class OllamaServer:
    """A real HTTP server on a free port, so cancelling aborts a real socket read."""

    def __init__(self, installed=()) -> None:
        self.installed = set(installed)
        self.pull_status = 200
        self.pull_lines: list[dict] = [
            {"status": "pulling manifest"},
            {"status": "pulling abc", "digest": "a", "total": 200, "completed": 50},
            {"status": "pulling abc", "digest": "a", "total": 200, "completed": 200},
            {"status": "verifying sha256 digest"},
            {"status": "success"},
        ]
        self.stall = False  # keep the download open until the client hangs up
        self.pulled: list[str] = []
        self.disconnected = threading.Event()
        self.before_reply = lambda: None
        # OpenAI-compatible routes: /v1 is served only when `openai` is true.
        self.openai = False
        self.chat_status = 200
        self.chats: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/v1"):
                    models = {"data": [{"id": name} for name in server.installed]}
                    code = 200 if server.openai and self.path == "/v1/models" else 404
                    body = json.dumps(models if code == 200 else {}).encode()
                else:
                    code = 404 if server.openai else 200
                    body = json.dumps(
                        {"models": [{"name": name} for name in server.installed]}
                    ).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                payload = json.loads(self.rfile.read(length))
                if self.path == "/v1/chat/completions":
                    server.chats.append(payload)
                    reply = {"choices": [{"message": {"content": '{"adapted_text": "ok"}'}}]}
                    body = json.dumps(reply).encode()
                    self.send_response(server.chat_status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                model = payload["model"]
                server.pulled.append(model)
                server.before_reply()
                self.send_response(server.pull_status)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for line in server.pull_lines:
                    self.chunk(json.dumps(line).encode() + b"\n")
                    if line.get("status") == "success":
                        server.installed.add(model)
                self.close_connection = True
                if server.stall:
                    self.connection.settimeout(10)
                    try:
                        if self.connection.recv(1, socket.MSG_PEEK) == b"":
                            server.disconnected.set()
                    except ConnectionError:
                        server.disconnected.set()
                    except TimeoutError:
                        pass
                else:
                    self.chunk(b"")

            def chunk(self, data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
