"""The Ollama server in use: its address, installed models and cancellable downloads."""

import json
import os
import socket
import threading
import urllib.request
import warnings
from collections.abc import Callable
from contextlib import suppress
from urllib.parse import urlsplit

import httpx

OLLAMA_HOST = "127.0.0.1:11434"  # where STAT starts its own server
DEFAULT_URL = f"http://{OLLAMA_HOST}"
# A download may pause for minutes while Ollama verifies a multi-gigabyte layer.
PULL_TIMEOUT = httpx.Timeout(10, read=600)

# urllib talks to OpenAI-compatible `/v1` servers; no proxy, as for the Ollama checks.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

Progress = Callable[[str, int | None], None]


class PullError(Exception):
    """Ollama could not download a model."""


def normalize_url(text: str) -> str:
    """`scheme://host[:port]`; a bare host means http on Ollama's port."""
    text = text.strip()
    bare = "://" not in text
    parts = urlsplit(f"http://{text}" if bare else text)
    port = parts.port  # raises ValueError for a port that is not a number in range
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or any(char.isspace() for char in parts.netloc)
        or "@" in parts.netloc
        or parts.path.rstrip("/") not in ("", "/v1")
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "Enter the server address as host, host:port or http://host:port, "
            "with /v1 for an OpenAI-compatible server."
        )
    suffix = ":11434" if bare and port is None else ""
    return f"{parts.scheme}://{parts.netloc}{suffix}{parts.path.rstrip('/')}"


def is_openai(url: str) -> bool:
    """An OpenAI-compatible server (llama.cpp, LM Studio, vLLM, Ollama `/v1`)."""
    return url.rstrip("/").endswith("/v1")


def _configured_url() -> str:
    """STAT_OLLAMA_URL if it is a usable address, else this computer."""
    if value := os.environ.get("STAT_OLLAMA_URL", "").strip():
        try:
            return normalize_url(value)
        except ValueError as error:
            warnings.warn(f"STAT_OLLAMA_URL ignored. {error}", stacklevel=2)
    return DEFAULT_URL


# The server in use: generation, model checks and downloads all go there.
OLLAMA_URL = _configured_url()


def installed_models(url: str | None = None) -> set[str] | None:
    """Names of the available models, or None if the server does not answer."""
    base = url or OLLAMA_URL
    try:
        if is_openai(base):
            with DIRECT.open(f"{base}/models", timeout=5) as reply:
                return {model["id"] for model in json.load(reply)["data"]}
        response = httpx.get(f"{base}/api/tags", timeout=5, trust_env=False)
        response.raise_for_status()
        return {model["name"] for model in response.json()["models"]}
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, KeyError, TypeError):
        return None


def resolve(url: str) -> str | None:
    """`url` if a server answers there, else `url/v1` if an OpenAI-compatible one does."""
    candidates = (url,) if is_openai(url) else (url, f"{url}/v1")
    return next((c for c in candidates if installed_models(c) is not None), None)


class ModelPull:
    """One streamed `/api/pull` that another thread can abort at once."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None

    def cancel(self) -> None:
        with self._lock:
            self.cancelled.set()
            if self._socket:
                # Unlike close(), shutdown() wakes a read blocked in another thread.
                with suppress(OSError):  # already closed by the server
                    self._socket.shutdown(socket.SHUT_RDWR)

    def run(self, progress: Progress) -> bool:
        """True once the model is installed, False if the download was cancelled."""
        if self.cancelled.is_set():
            return False
        layers: dict[str, tuple[int, int]] = {}  # digest -> (completed, total) bytes
        percent = reported = None
        try:
            with httpx.stream(
                "POST",
                f"{OLLAMA_URL}/api/pull",
                json={"model": self.model},
                timeout=PULL_TIMEOUT,
                trust_env=False,
            ) as response:
                with self._lock:
                    stream = response.extensions["network_stream"]
                    self._socket = stream.get_extra_info("socket")
                if self.cancelled.is_set():  # while connecting: no socket to shut yet
                    return False
                if response.is_error:
                    response.read()
                    raise PullError(f"Ollama refused the download: {response.text}")
                for line in response.iter_lines():
                    if self.cancelled.is_set():
                        return False
                    part = json.loads(line)
                    if error := part.get("error"):
                        raise PullError(error)
                    if part.get("status") == "success":
                        return True
                    if total := part.get("total"):
                        layers[part.get("digest")] = (part.get("completed", 0), total)
                        done, size = map(sum, zip(*layers.values()))
                        percent = done * 100 // size
                    if (update := (part.get("status", ""), percent)) != reported:
                        reported = update
                        progress(*update)
        except (httpx.HTTPError, ValueError) as error:
            if not self.cancelled.is_set():
                raise PullError(f"The download failed: {error}") from error
        finally:
            with self._lock:
                self._socket = None
        if self.cancelled.is_set():
            return False
        raise PullError("Ollama ended the download early.")


class ModelDownloads:
    """At most one background download, with a snapshot that the interface polls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pull: ModelPull | None = None
        self._state: dict | None = None

    def snapshot(self) -> dict | None:
        with self._lock:
            return dict(self._state) if self._state else None

    def start(self, model: str) -> bool:
        """Download in the background; False while a different model is downloading."""
        with self._lock:
            if self._state and self._state["state"] == "downloading":
                return self._state["model"] == model
            pull = self._pull = ModelPull(model)
            self._state = {
                "model": model,
                "state": "downloading",
                "status": "starting",
                "percent": None,
            }
        threading.Thread(target=self._run, args=(pull,), daemon=True).start()
        return True

    def cancel(self) -> None:
        """Abort a running download, or dismiss the result of a finished one."""
        with self._lock:
            pull, self._pull, self._state = self._pull, None, None
        if pull:
            pull.cancel()

    def _run(self, pull: ModelPull) -> None:
        def progress(status: str, percent: int | None) -> None:
            self._update(pull, status=status, percent=percent)

        try:
            if pull.run(progress):
                self._update(pull, state="done", status="installed", percent=100)
        except PullError as error:
            self._update(pull, state="error", status=str(error))

    def _update(self, pull: ModelPull, **changes) -> None:
        with self._lock:
            if pull is self._pull:  # a cancelled download no longer reports
                self._state.update(changes)
