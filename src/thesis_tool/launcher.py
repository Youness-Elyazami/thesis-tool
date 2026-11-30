"""Desktop launcher: provision what STAT needs, serve it and open it in a window."""

import argparse
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import suppress
from pathlib import Path

import httpx
import spacy
import uvicorn

from thesis_tool.adapter import MODEL
from thesis_tool.app import DEFAULT_DB_PATH, app
from thesis_tool.ollama_models import (
    OLLAMA_HOST,
    ModelPull,
    Progress,
    PullError,
    installed_models,
)

TITLE = "STAT — Smart Test Adaptation Tool"
HOST = "127.0.0.1"
PORT = 8765
STARTUP_TIMEOUT_S = 120  # loading the language models is slow on a first run
OLLAMA_START_TIMEOUT_S = 30
SPACY_MODEL = "en_core_web_sm"
# The same wheel as in pyproject.toml, for environments that `uv sync` did not make.
SPACY_MODEL_URL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    f"{SPACY_MODEL}-3.8.0/{SPACY_MODEL}-3.8.0-py3-none-any.whl"
)
WINGET_INSTALL = (
    "winget", "install", "--id", "Ollama.Ollama", "-e", "--silent",
    "--accept-package-agreements", "--accept-source-agreements",
)  # fmt: skip
SCRIPT_INSTALL = ("sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh")
# Qt ends the whole process when it cannot start, so it is tried in a child first.
QT_PROBE = (
    "from qtpy import QtWebEngineWidgets; from qtpy.QtWidgets import QApplication; "
    "QApplication(['STAT'])"
)
BROWSERS = (
    "chromium", "chromium-browser", "brave", "brave-browser",
    "microsoft-edge", "microsoft-edge-stable", "msedge",
)  # fmt: skip
SPLASH = """<!doctype html><meta charset="utf-8">
<style>
  :root { color-scheme: light; }
  body { font: 15px/1.6 Tahoma, "DejaVu Sans", Verdana, sans-serif; display: grid;
    place-content: center; min-height: 100vh; margin: 0; padding: 0 24px; color: #242e24;
    background: #e6efe6 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' shape-rendering='crispEdges'%3E%3Cpath fill='%23d2dfd2' d='M0 0h24v1H0zM0 1h1v23H0z'/%3E%3C/svg%3E"); }
  main { width: min(28rem, 85vw); text-align: center; background: #faf7f0;
    border: 2px solid #242e24; box-shadow: 4px 4px 0 #242e24; }
  h1 { margin: 0; padding: 7px 12px; background: #ee8b3a; border-bottom: 2px solid #242e24;
    font: 700 1rem/1.4 "Cascadia Mono", "DejaVu Sans Mono", Consolas, monospace; }
  p { margin: 20px 20px 12px; }
  progress { appearance: none; width: calc(100% - 40px); height: 18px; margin-bottom: 24px;
    border: 2px solid #242e24; background: #fffdf8; }
  progress::-webkit-progress-bar { background: #fffdf8; }
  progress::-webkit-progress-value, progress:indeterminate {
    background: #ee8b3a url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='8' height='8' shape-rendering='crispEdges'%3E%3Cpath fill='%23fffdf8' d='M6 0h2v8H6z'/%3E%3C/svg%3E"); }
  progress:indeterminate { animation: march .6s steps(4) infinite; }
  progress:indeterminate::-webkit-progress-bar { background: transparent; }
  @keyframes march { to { background-position: 8px 0; } }
  @media (prefers-reduced-motion: reduce) { progress:indeterminate { animation: none; } }
</style>
<main>
<h1>STAT — Smart Test Adaptation Tool</h1>
<p id="message" role="status">Starting STAT…</p>
<progress id="bar" max="100"></progress>
</main>
<script>
  function show(message, percent) {
    document.getElementById("message").textContent = message;
    const bar = document.getElementById("bar");
    if (percent === null) bar.removeAttribute("value"); else bar.value = percent;
  }
</script>"""


class SetupError(Exception):
    """A dependency could not be installed or started."""


# --- provisioning ---


def run_installer(command: tuple[str, ...]) -> int:
    """Run an installer in the current terminal, if any; Windows opens no new one."""
    options = {}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(command, **options).returncode


def ensure_spacy_model(progress: Progress) -> None:
    if spacy.util.is_package(SPACY_MODEL):
        return
    progress("Installing the English language model…", None)
    code = run_installer((sys.executable, "-m", "pip", "install", SPACY_MODEL_URL))
    importlib.invalidate_caches()
    if code or not spacy.util.is_package(SPACY_MODEL):
        raise SetupError(
            f"The spaCy model {SPACY_MODEL} could not be installed (exit code {code}). "
            "Run `uv sync` in the STAT folder."
        )


def ollama_locations() -> list[Path]:
    """Standard install paths, for a PATH that does not list Ollama (yet)."""
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        return [Path(local, "Programs", "Ollama", "ollama.exe")] if local else []
    return [
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path("/usr/local/bin/ollama"),
    ]


def find_ollama() -> str | None:
    return shutil.which("ollama") or next(
        (str(path) for path in ollama_locations() if path.is_file()), None
    )


def install_ollama(progress: Progress) -> str:
    progress("Installing Ollama… (an administrator password may be requested)", None)
    code = run_installer(WINGET_INSTALL if sys.platform == "win32" else SCRIPT_INSTALL)
    # `curl | sh` exits with 0 when the download fails, so look for the program.
    if executable := find_ollama():
        return executable
    raise SetupError(
        f"Ollama could not be installed (exit code {code}). Install it from "
        "https://ollama.com/download."
    )


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def start_ollama(progress: Progress) -> subprocess.Popen | None:
    """Make Ollama answer, installing it if needed; the server if STAT started it."""
    if installed_models() is not None:
        return None
    executable = find_ollama() or install_ollama(progress)
    if installed_models() is not None:  # the installer started it
        return None
    progress("Starting Ollama…", None)
    if sys.platform == "win32":
        detach = {"creationflags": subprocess.CREATE_NO_WINDOW}
    else:
        detach = {"start_new_session": True}
    process = subprocess.Popen(
        [executable, "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=os.environ | {"OLLAMA_HOST": OLLAMA_HOST},
        **detach,
    )
    deadline = time.monotonic() + OLLAMA_START_TIMEOUT_S
    while installed_models() is None:
        if time.monotonic() > deadline:
            stop(process)
            raise SetupError("Ollama was started but does not answer.")
        time.sleep(0.2)
    return process


def ensure_environment(
    progress: Progress, pull: ModelPull | None = None
) -> subprocess.Popen | None:
    """Install whatever is missing; return the Ollama server if STAT started it.

    Only the spaCy model is required: without Ollama or the default model, STAT
    still opens for diagnosis and the control condition.
    """
    ensure_spacy_model(progress)
    pull = pull or ModelPull(MODEL)
    process = None
    try:
        process = start_ollama(progress)
        installed = installed_models()
        if installed is None:
            raise SetupError("Ollama does not answer.")
        if pull.model not in installed:
            pull.run(
                lambda status, percent: progress(
                    f"Downloading {pull.model}: {status}"
                    + ("" if percent is None else f" ({percent}%)"),
                    percent,
                )
            )
    except (SetupError, PullError, OSError) as error:
        progress(f"{error} STAT opens without the language model.", None)
    except BaseException:
        if process:
            stop(process)
        raise
    return process


# --- web server ---


def bind_socket(host: str) -> socket.socket:
    """A socket bound to the preferred port, or to a free one if that is taken."""
    sock = socket.socket()
    # Allows an immediate restart. On Windows it would share a port already in use.
    if sys.platform != "win32":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, PORT))
    except OSError:
        sock.bind((host, 0))
    return sock


def lan_address() -> str:
    """This computer's address on the local network; no packet is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
        except OSError:
            return HOST
        return probe.getsockname()[0]


def wait_until_ready(url: str, thread: threading.Thread) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while thread.is_alive() and time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2, trust_env=False).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError("STAT's web server did not start.")


class Session:
    """The processes behind one run of STAT."""

    def __init__(self, lan: bool) -> None:
        self.lan = lan
        self.pull = ModelPull(MODEL)  # cancelled when the startup window is closed
        self.url: str | None = None
        self.error: Exception | None = None  # why starting in the window failed
        self.server: uvicorn.Server | None = None
        self.thread: threading.Thread | None = None
        self._ollama: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def start(self, progress: Progress) -> str | None:
        """Provision and serve, once; the address, or None if cancelled."""
        with self._lock:
            if self.url or self.pull.cancelled.is_set():
                return self.url
            self._ollama = self._ollama or ensure_environment(progress, self.pull)
            if self.pull.cancelled.is_set():
                return None
            progress("Loading the language tools…", None)
            sock = bind_socket("0.0.0.0" if self.lan else HOST)
            port = sock.getsockname()[1]
            url = f"http://{HOST}:{port}"
            app.state.quit = None
            app.state.lan_url = (
                f"http://{lan_address()}:{port}" if self.lan else None
            )
            # No proxy headers: the client address decides who may read study records.
            self.server = uvicorn.Server(
                uvicorn.Config(app, log_level="warning", proxy_headers=False)
            )
            self.thread = threading.Thread(
                target=self.server.run, kwargs={"sockets": [sock]}, daemon=True
            )
            self.thread.start()
            wait_until_ready(url, self.thread)
            if self.lan:
                print(f"Classroom address: {app.state.lan_url}")
            self.url = url
            return url

    def close(self) -> None:
        self.pull.cancel()
        with self._lock:  # waits for an installer that is still running
            if self.thread:
                self.server.should_exit = True
                self.thread.join(timeout=10)
            if self._ollama:
                stop(self._ollama)


# --- window ---


def print_progress(message: str, percent: int | None) -> None:
    print(message, file=sys.stderr)


def load_window(window, session: Session) -> None:
    """Show progress in the window, then STAT itself. Runs beside the GUI loop."""

    def progress(message: str, percent: int | None) -> None:
        print_progress(message, percent)
        with suppress(Exception):  # the window may have been closed
            window.run_js(f"show({json.dumps(message)}, {json.dumps(percent)})")

    try:
        url = session.start(progress)
    except Exception as error:
        session.error = error
        progress(f"STAT could not start: {error}", None)
        return
    if url and not session.pull.cancelled.is_set():
        window.load_url(url)


def qt_starts() -> bool:
    try:
        probe = subprocess.run(
            [sys.executable, "-c", QT_PROBE], capture_output=True, timeout=60
        )
    except subprocess.TimeoutExpired:
        return False
    if probe.returncode:
        print(probe.stderr.decode(errors="replace"), file=sys.stderr)
    return probe.returncode == 0


def open_window(session: Session) -> bool:
    """Run STAT in a native window until it is closed; False if that is impossible."""
    linux = sys.platform.startswith("linux")
    if linux:
        # Chromium's sandbox crashes with some Wayland / GBM graphics drivers.
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        if not qt_starts():
            print("Qt could not start; using the web browser.", file=sys.stderr)
            return False
    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True  # for Export CSV
        window = webview.create_window(
            TITLE, html=SPLASH, width=1200, height=850, text_select=True
        )
        window.events.closed += session.pull.cancel
        # sys.exit() raised inside the GUI loop crashes Qt and would orphan Ollama,
        # so termination closes the window. destroy() may wait: not in the handler.
        previous = signal.signal(
            signal.SIGTERM,
            lambda *_: threading.Thread(target=window.destroy).start(),
        )
        try:
            webview.start(
                load_window,
                (window, session),
                gui="qt" if linux else None,
                private_mode=False,  # keeps the chosen theme between sessions
            )
        finally:
            signal.signal(signal.SIGTERM, previous)
    except Exception as error:  # each missing GUI backend fails in its own way
        print(f"No native window ({error}); using the web browser.", file=sys.stderr)
        return False
    return True


def app_browser() -> str | None:
    """A Chromium-based browser, which can show STAT without tabs or address bar."""
    if sys.platform == "win32":
        roots = filter(None, map(os.environ.get, ("PROGRAMFILES(X86)", "PROGRAMFILES")))
        installed = [
            Path(root, "Microsoft", "Edge", "Application", "msedge.exe")
            for root in roots
        ]
    else:
        installed = [
            Path("/Applications", f"{name}.app", "Contents", "MacOS", name)
            for name in ("Chromium", "Brave Browser", "Microsoft Edge")
        ]
    return next(filter(None, map(shutil.which, BROWSERS)), None) or next(
        (str(path) for path in installed if path.is_file()), None
    )


def open_browser(url: str) -> None:
    if browser := app_browser():
        try:
            subprocess.Popen([browser, f"--app={url}"])
            return
        except OSError as error:
            print(f"{browser} could not be started: {error}", file=sys.stderr)
    webbrowser.open(url)


def serve_in_browser(session: Session) -> None:
    url = session.start(print_progress)
    if not url:
        return
    # A browser window cannot end the program, so the page offers Quit STAT.
    app.state.quit = lambda: setattr(session.server, "should_exit", True)
    print(f"STAT is running at {url}; press Ctrl+C to stop.")
    open_browser(url)
    while session.thread.is_alive():  # a bare join() ignores Ctrl+C on Windows
        session.thread.join(0.5)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="stat-app", description=TITLE)
    parser.add_argument(
        "--lan",
        action="store_true",
        help="let other devices on this network use STAT (classroom sessions)",
    )
    args = parser.parse_args(argv)
    if sys.stderr is None:  # stat-gui on Windows has no console
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        log = DEFAULT_DB_PATH.parent / "stat.log"
        sys.stdout = sys.stderr = log.open("a", encoding="utf-8", buffering=1)
    # Turn termination into a normal exit, so that Ollama is stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())

    session = Session(args.lan)
    try:
        if not open_window(session):
            serve_in_browser(session)
        elif session.error:
            raise session.error
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


if __name__ == "__main__":
    main()
