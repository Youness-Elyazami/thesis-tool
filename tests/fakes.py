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
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                body = json.dumps(
                    {"models": [{"name": name} for name in server.installed]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                model = json.loads(self.rfile.read(length))["model"]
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
