"""Desktop launcher: start Ollama if needed, serve STAT and open it in a window."""

import argparse
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser

import httpx
import uvicorn

from thesis_tool.app import DEFAULT_DB_PATH, app

TITLE = "STAT — Smart Test Adaptation Tool"
HOST = "127.0.0.1"
PORT = 8765
OLLAMA_PORT = 11434
STARTUP_TIMEOUT_S = 120  # loading the language models is slow on a first run


def start_ollama() -> subprocess.Popen | None:
    """A detached `ollama serve` if nothing answers on its port, else None."""
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex((HOST, OLLAMA_PORT)) == 0:
            return None
    if sys.platform == "win32":
        detach = {"creationflags": subprocess.CREATE_NO_WINDOW}
    else:
        detach = {"start_new_session": True}
    try:
        return subprocess.Popen(
            ["ollama", "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **detach,
        )
    except OSError as error:
        print(f"Ollama could not be started: {error}", file=sys.stderr)
        return None


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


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


def open_window(url: str) -> bool:
    """Show STAT in a native window until it is closed; False if that is impossible."""
    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True  # for Export CSV
        webview.create_window(TITLE, url, width=1200, height=850, text_select=True)
        webview.start()
    except Exception as error:  # each missing GUI backend fails in its own way
        print(f"No native window ({error}); using the web browser.", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="stat-app", description=TITLE)
    parser.add_argument(
        "--lan",
        action="store_true",
        help="let other devices on this network use STAT (classroom sessions)",
    )
    args = parser.parse_args(argv)
    if sys.stderr is None:  # pythonw, used by the Windows shortcut, has no console
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        log = DEFAULT_DB_PATH.parent / "stat.log"
        sys.stdout = sys.stderr = log.open("a", encoding="utf-8", buffering=1)
    # Turn termination into a normal exit, so that Ollama is stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())

    ollama = start_ollama()
    server = thread = None
    try:
        sock = bind_socket("0.0.0.0" if args.lan else HOST)
        port = sock.getsockname()[1]
        url = f"http://{HOST}:{port}"
        app.state.quit = None
        app.state.lan_url = f"http://{lan_address()}:{port}" if args.lan else None
        # No proxy headers: the client address decides who may read study records.
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", proxy_headers=False)
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        wait_until_ready(url, thread)
        if args.lan:
            print(f"Classroom address: {app.state.lan_url}")
        if not open_window(url):
            # A browser tab cannot end the program, so the page offers Quit STAT.
            app.state.quit = lambda: setattr(server, "should_exit", True)
            print(f"STAT is running at {url}; press Ctrl+C to stop.")
            webbrowser.open(url)
            while thread.is_alive():  # a bare join() ignores Ctrl+C on Windows
                thread.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if thread:
            server.should_exit = True
            thread.join(timeout=10)
        if ollama:
            stop(ollama)


if __name__ == "__main__":
    main()
