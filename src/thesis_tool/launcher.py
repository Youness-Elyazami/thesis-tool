"""Desktop launcher: provision what STAT needs, serve it and open the browser."""

import argparse
import importlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import spacy
import uvicorn

from thesis_tool import ollama_models
from thesis_tool.adapter import MODEL
from thesis_tool.app import DEFAULT_DB_PATH, app
from thesis_tool.ollama_models import (
    OLLAMA_HOST,
    ModelPull,
    Progress,
    PullError,
    installed_models,
)
from thesis_tool.profiler import get_profiler
from thesis_tool.startup import StartupPage

TITLE = "STAT — Smart Text Adaptation Tool"
HOST = "127.0.0.1"
PORT = 8765
STARTUP_TIMEOUT_S = 120  # loading the language models is slow on a first run
OLLAMA_START_TIMEOUT_S = 30
SHUTDOWN_TIMEOUT_S = 10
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
    """Make Ollama answer, installing it if needed; the server if STAT started it.

    A configured remote server that answers is used as it is.
    """
    if installed_models() is not None:
        return None
    if ollama_models.OLLAMA_URL != ollama_models.DEFAULT_URL:
        progress(
            f"No Ollama server answers at {ollama_models.OLLAMA_URL}; "
            "using this computer instead.",
            None,
        )
        ollama_models.OLLAMA_URL = ollama_models.DEFAULT_URL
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


def serve(sock: socket.socket, url: str) -> None:
    """Serve STAT on the socket until it is asked to stop."""
    # No proxy headers: the client address decides who may read study records.
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="warning", proxy_headers=False)
    )
    # Closing a browser tab ends nothing, so the page offers Quit STAT.
    app.state.quit = lambda: setattr(server, "should_exit", True)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        wait_until_ready(url, thread)
        # A bare join() ignores Ctrl+C on Windows.
        while thread.is_alive() and not server.should_exit:
            thread.join(0.5)
    finally:
        server.should_exit = True
        thread.join(SHUTDOWN_TIMEOUT_S)  # a model call may still be running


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

    sock = bind_socket("0.0.0.0" if args.lan else HOST)
    port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    app.state.lan_url = f"http://{lan_address()}:{port}" if args.lan else None
    pull = ModelPull(MODEL)  # cancelled by Quit STAT on the startup page
    ollama = None
    try:
        with StartupPage(sock, pull.cancel) as page:

            def progress(message: str, percent: int | None, failed=False) -> None:
                print(message, file=sys.stderr)
                page.show(message, percent, failed)

            if args.lan:
                print(f"Classroom address: {app.state.lan_url}")
            print(f"STAT is at {url}; use Quit STAT or press Ctrl+C to stop.")
            webbrowser.open(url)
            try:
                ollama = ensure_environment(progress, pull)
                progress("Loading the language tools…", None)
                get_profiler()  # loaded now, while the page can still say so
            except Exception as error:
                progress(f"STAT could not start: {error}", None, failed=True)
                while not page.quit.wait(0.5):  # as join(): Windows and Ctrl+C
                    pass
                raise
        if not page.quit.is_set():
            serve(sock, url)
    except KeyboardInterrupt:
        pass
    finally:
        if ollama:
            stop(ollama)
        sock.close()


if __name__ == "__main__":
    main()
