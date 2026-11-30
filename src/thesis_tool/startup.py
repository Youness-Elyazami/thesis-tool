"""The page the browser shows while STAT installs and starts what it needs.

It is served before the spaCy model exists, so STAT's own app cannot serve it. The
standard-library server leaves the socket open for that app to take over.
"""

import json
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from thesis_tool.app import LOCAL_CLIENTS, PACKAGE_DIR

PAGE = (PACKAGE_DIR / "templates" / "startup.html").read_bytes()


class StartupPage:
    """Shows progress on a bound socket and offers Quit STAT on this computer."""

    def __init__(self, sock: socket.socket, cancel: Callable[[], None]) -> None:
        self.cancel = cancel
        self.quit = threading.Event()
        self.show("Starting STAT…")
        self._server = ThreadingHTTPServer(
            sock.getsockname(), _Handler, bind_and_activate=False
        )
        self._server.socket.close()  # the unbound one it just made
        self._server.socket = sock
        self._server.page = self

    def show(
        self, message: str, percent: int | None = None, failed: bool = False
    ) -> None:
        self.status = {"message": message, "percent": percent, "failed": failed}

    def __enter__(self) -> "StartupPage":
        self._server.server_activate()
        threading.Thread(
            target=self._server.serve_forever, args=(0.1,), daemon=True
        ).start()
        return self

    def __exit__(self, *error) -> None:
        self._server.shutdown()  # not server_close(): the socket stays open


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/startup":
            self._reply("text/html; charset=utf-8", PAGE)
            return
        status = self.server.page.status | {"can_quit": self._is_host()}
        self._reply("application/json", json.dumps(status).encode())

    def do_POST(self) -> None:
        # Another website cannot send this header without a refused CORS preflight.
        if (
            self.path != "/quit"
            or not self._is_host()
            or "X-STAT-Quit" not in self.headers
        ):
            self.send_error(403)
            return
        self._reply("application/json", b'{"quitting": true}')  # before STAT exits
        self.server.page.quit.set()  # first: cancelling lets the launcher continue
        self.server.page.cancel()

    def log_message(self, *args) -> None:
        """Requests are not logged; the launcher prints the progress."""

    def _is_host(self) -> bool:
        return self.client_address[0] in LOCAL_CLIENTS

    def _reply(self, content_type: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # The same address serves STAT itself a moment later.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
