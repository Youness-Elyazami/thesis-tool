import importlib.util
import json
import os
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import spacy
import webview

from fakes import FakeOllama
from thesis_tool import launcher, ollama_models
from thesis_tool.app import create_app
from thesis_tool.profiler import get_profiler

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
NO_WINDOW = 0x08000000


class FakeProcess:
    def __init__(self) -> None:
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None) -> int:
        return 0


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def silent(message, percent):
    pass


@pytest.fixture
def on_platform(monkeypatch):
    def switch(platform: str) -> None:
        monkeypatch.setattr(launcher.sys, "platform", platform)
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", NO_WINDOW, raising=False)

    return switch


@pytest.fixture
def spawned(monkeypatch):
    calls = []

    def popen(command, **options):
        calls.append((command, options))
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


@pytest.fixture
def installers(monkeypatch):
    """Records installer commands instead of running them."""
    commands = []
    monkeypatch.setattr(
        launcher, "run_installer", lambda command: commands.append(command) or 0
    )
    return commands


def answers(monkeypatch, *states):
    """installed_models() returns each state in turn, then repeats the last one."""
    queue = list(states)
    monkeypatch.setattr(
        launcher,
        "installed_models",
        lambda: queue.pop(0) if len(queue) > 1 else queue[0],
    )


# --- project declaration ---


def test_project_registers_console_and_windowless_commands():
    target = "thesis_tool.launcher:main"

    assert PROJECT["project"]["scripts"]["stat-app"] == target
    assert PROJECT["project"]["gui-scripts"]["stat-gui"] == target


def test_webview_backend_depends_on_the_platform():
    dependencies = PROJECT["project"]["dependencies"]

    assert "pywebview>=6.2.1 ; sys_platform != 'linux'" in dependencies
    assert "pywebview[qt]>=6.2.1 ; sys_platform == 'linux'" in dependencies


def test_spacy_model_is_pinned_to_the_wheel_for_the_installed_spacy():
    version = ".".join(spacy.__version__.split(".")[:2]) + ".0"
    source = PROJECT["tool"]["uv"]["sources"]["en-core-web-sm"]["url"]

    assert f"en-core-web-sm=={version}" in PROJECT["project"]["dependencies"]
    assert source == launcher.SPACY_MODEL_URL
    assert source.endswith(f"en_core_web_sm-{version}-py3-none-any.whl")


# --- spaCy model ---


def test_installed_spacy_model_is_skipped(installers):
    launcher.ensure_spacy_model(lambda *update: pytest.fail("reported work"))

    assert installers == []


def test_missing_spacy_model_is_installed_into_this_environment(
    monkeypatch, installers
):
    found = iter([False, True])
    monkeypatch.setattr(spacy.util, "is_package", lambda name: next(found))

    launcher.ensure_spacy_model(silent)

    assert installers == [
        (sys.executable, "-m", "pip", "install", launcher.SPACY_MODEL_URL)
    ]


@pytest.mark.parametrize(("code", "found"), [(1, False), (0, False), (1, True)])
def test_failed_spacy_install_is_fatal(monkeypatch, code, found):
    results = iter([False, found])
    monkeypatch.setattr(spacy.util, "is_package", lambda name: next(results))
    monkeypatch.setattr(launcher, "run_installer", lambda command: code)

    with pytest.raises(launcher.SetupError, match="uv sync"):
        launcher.ensure_environment(silent)


@pytest.mark.parametrize(
    ("platform", "options"),
    [("win32", {"creationflags": NO_WINDOW}), ("linux", {})],
)
def test_installers_open_no_new_console(monkeypatch, on_platform, platform, options):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=3)

    on_platform(platform)
    monkeypatch.setattr(subprocess, "run", run)

    assert launcher.run_installer(("tool",)) == 3
    assert calls == [(("tool",), options)]


# --- finding and installing Ollama ---


def test_ollama_on_the_path_is_used(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")

    assert launcher.find_ollama() == "/bin/ollama"


def test_ollama_outside_the_path_is_found(monkeypatch, tmp_path):
    binary = tmp_path / "ollama"
    binary.touch()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(
        launcher, "ollama_locations", lambda: [tmp_path / "none", binary]
    )

    assert launcher.find_ollama() == str(binary)


def test_absent_ollama_is_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(launcher, "ollama_locations", lambda: [tmp_path / "none"])

    assert launcher.find_ollama() is None


def test_standard_locations_depend_on_the_platform(monkeypatch, on_platform):
    on_platform("win32")
    monkeypatch.setenv("LOCALAPPDATA", "local")
    assert launcher.ollama_locations() == [
        Path("local", "Programs", "Ollama", "ollama.exe")
    ]
    monkeypatch.delenv("LOCALAPPDATA")
    assert launcher.ollama_locations() == []

    on_platform("darwin")
    assert launcher.ollama_locations() == [
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path("/usr/local/bin/ollama"),
    ]


@pytest.mark.parametrize(
    ("platform", "command"),
    [
        (
            "win32",
            "winget install --id Ollama.Ollama -e --silent "
            "--accept-package-agreements --accept-source-agreements",
        ),
        ("linux", "sh -c curl -fsSL https://ollama.com/install.sh | sh"),
        ("darwin", "sh -c curl -fsSL https://ollama.com/install.sh | sh"),
    ],
)
def test_missing_ollama_is_installed_silently(
    monkeypatch, on_platform, installers, platform, command
):
    on_platform(platform)
    monkeypatch.setattr(launcher, "find_ollama", lambda: "/new/ollama")

    assert launcher.install_ollama(silent) == "/new/ollama"
    assert [" ".join(c) for c in installers] == [command]


def test_install_that_leaves_no_program_is_an_error(monkeypatch, installers):
    monkeypatch.setattr(launcher, "find_ollama", lambda: None)

    with pytest.raises(launcher.SetupError, match="ollama.com/download"):
        launcher.install_ollama(silent)


# --- starting Ollama ---


def test_running_ollama_is_left_alone(monkeypatch, spawned):
    answers(monkeypatch, set())
    monkeypatch.setattr(launcher, "find_ollama", lambda: pytest.fail("searched"))

    assert launcher.start_ollama(silent) is None
    assert spawned == []


@pytest.mark.parametrize(
    ("platform", "option", "value"),
    [("linux", "start_new_session", True), ("win32", "creationflags", NO_WINDOW)],
)
def test_stopped_ollama_is_started_silently(
    monkeypatch, on_platform, spawned, platform, option, value
):
    on_platform(platform)
    answers(monkeypatch, None, None, set())
    monkeypatch.setattr(launcher, "find_ollama", lambda: "/bin/ollama")
    monkeypatch.setattr(launcher, "install_ollama", lambda p: pytest.fail("install"))

    assert isinstance(launcher.start_ollama(silent), FakeProcess)

    ((command, options),) = spawned
    assert command == ["/bin/ollama", "serve"]
    assert options[option] == value
    # Windows: CREATE_NO_WINDOW alone, as DETACHED_PROCESS would cancel it.
    assert len({"creationflags", "start_new_session"} & options.keys()) == 1
    assert options["stdout"] == options["stderr"] == subprocess.DEVNULL
    assert options["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"


def test_absent_ollama_is_installed_then_started(monkeypatch, spawned):
    answers(monkeypatch, None, None, set())
    monkeypatch.setattr(launcher, "find_ollama", lambda: None)
    monkeypatch.setattr(launcher, "install_ollama", lambda progress: "/new/ollama")

    launcher.start_ollama(silent)

    assert spawned[0][0] == ["/new/ollama", "serve"]


def test_server_started_by_the_installer_is_reused(monkeypatch, spawned):
    answers(monkeypatch, None, set())
    monkeypatch.setattr(launcher, "find_ollama", lambda: None)
    monkeypatch.setattr(launcher, "install_ollama", lambda progress: "/new/ollama")

    assert launcher.start_ollama(silent) is None
    assert spawned == []


def test_unresponsive_server_is_stopped(monkeypatch):
    process = FakeProcess()
    answers(monkeypatch, None)
    monkeypatch.setattr(launcher, "find_ollama", lambda: "/bin/ollama")
    monkeypatch.setattr(subprocess, "Popen", lambda command, **options: process)
    monkeypatch.setattr(launcher, "OLLAMA_START_TIMEOUT_S", 0)

    with pytest.raises(launcher.SetupError, match="does not answer"):
        launcher.start_ollama(silent)

    assert process.terminated


def test_stuck_process_is_killed():
    class Stuck(FakeProcess):
        killed = False

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("ollama", timeout)

        def kill(self):
            self.killed = True

    process = Stuck()
    launcher.stop(process)

    assert process.terminated and process.killed


# --- whole pre-flight, against a fake Ollama server ---


def test_complete_environment_needs_no_work(ollama_server, installers, spawned):
    updates = []

    for _ in range(2):  # idempotent
        assert launcher.ensure_environment(lambda *u: updates.append(u)) is None

    assert updates == [] and installers == [] and spawned == []
    assert ollama_server.pulled == []


def test_missing_default_model_is_pulled_with_live_percentages(ollama_server):
    ollama_server.installed = {"qwen3.5:9b"}
    updates = []

    launcher.ensure_environment(lambda *u: updates.append(u))

    assert ollama_server.pulled == ["qwen3.5:4b"]
    assert ("Downloading qwen3.5:4b: pulling abc (25%)", 25) in updates
    assert ("Downloading qwen3.5:4b: pulling manifest", None) in updates
    launcher.ensure_environment(silent)
    assert ollama_server.pulled == ["qwen3.5:4b"]


def test_cancelled_startup_download_is_quiet(ollama_server):
    ollama_server.installed.clear()
    pull = ollama_models.ModelPull("qwen3.5:4b")
    updates = []

    def progress(message, percent):
        updates.append(message)
        pull.cancel()

    launcher.ensure_environment(progress, pull)

    assert len(updates) == 1


@pytest.mark.parametrize(
    "failure",
    [launcher.SetupError("Ollama could not be installed."), FileNotFoundError("winget")],
)
def test_stat_still_opens_without_ollama(monkeypatch, failure):
    def fail(progress):
        raise failure

    monkeypatch.setattr(launcher, "start_ollama", fail)
    updates = []

    assert launcher.ensure_environment(lambda *u: updates.append(u)) is None
    assert "opens without the language model" in updates[-1][0]


def test_failed_download_keeps_the_started_server(monkeypatch, ollama_server):
    process = FakeProcess()
    ollama_server.installed.clear()
    ollama_server.pull_lines = [{"error": "no space left"}]
    monkeypatch.setattr(launcher, "start_ollama", lambda progress: process)
    updates = []

    assert launcher.ensure_environment(lambda *u: updates.append(u)) is process
    assert "no space left" in updates[-1][0] and not process.terminated


def test_silent_server_is_reported(monkeypatch):
    answers(monkeypatch, None)
    monkeypatch.setattr(launcher, "start_ollama", lambda progress: None)
    updates = []

    launcher.ensure_environment(lambda *u: updates.append(u))

    assert "does not answer" in updates[-1][0]


def test_interrupted_preflight_stops_the_server(monkeypatch, ollama_server):
    process = FakeProcess()
    ollama_server.installed.clear()
    monkeypatch.setattr(launcher, "start_ollama", lambda progress: process)

    def interrupt(message, percent):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        launcher.ensure_environment(interrupt)

    assert process.terminated


# --- port, window and browser ---


def test_preferred_port_is_used_when_free(monkeypatch):
    port = free_port()
    monkeypatch.setattr(launcher, "PORT", port)

    with launcher.bind_socket("127.0.0.1") as sock:
        assert sock.getsockname() == ("127.0.0.1", port)


def test_busy_port_falls_back_to_a_free_one(monkeypatch):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        monkeypatch.setattr(launcher, "PORT", other.getsockname()[1])

        with launcher.bind_socket("127.0.0.1") as sock:
            assert sock.getsockname()[1] not in (0, other.getsockname()[1])


class Events(list):
    def __iadd__(self, handler):
        self.append(handler)
        return self


class FakeWindow:
    def __init__(self) -> None:
        self.events = SimpleNamespace(closed=Events())
        self.scripts: list[str] = []
        self.urls: list[str] = []
        self.destroyed = threading.Event()

    def run_js(self, script: str) -> None:
        self.scripts.append(script)

    def load_url(self, url: str) -> None:
        self.urls.append(url)

    def destroy(self) -> None:
        self.destroyed.set()


@pytest.fixture
def gui(monkeypatch):
    """A fake pywebview that runs the start function, as the GUI loop would."""
    shown = SimpleNamespace(window=FakeWindow(), created=None, backend=None)

    def create_window(title, **options):
        shown.created = (title, options)
        return shown.window

    def start(function, args, gui, **options):
        shown.backend, shown.start_options = gui, options
        function(*args)

    monkeypatch.setattr(webview, "create_window", create_window)
    monkeypatch.setattr(webview, "start", start)
    monkeypatch.setattr(launcher, "qt_starts", lambda: True)
    return shown


def stub_session(url="http://127.0.0.1:1"):
    pull = ollama_models.ModelPull("qwen3.5:4b")

    def start(progress):
        progress('Downloading "model" (5%)', 5)
        return url

    return SimpleNamespace(pull=pull, start=start, error=None)


def test_termination_closes_the_window_instead_of_raising_in_its_loop(
    monkeypatch, gui
):
    before = signal.getsignal(signal.SIGTERM)

    def terminated_while_open(function, args, gui, **options):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr(webview, "start", terminated_while_open)

    assert launcher.open_window(stub_session()) is True
    assert gui.window.destroyed.wait(3)
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.parametrize(("platform", "backend"), [("linux", "qt"), ("win32", None)])
def test_native_window_shows_progress_then_stat(
    monkeypatch, on_platform, gui, platform, backend
):
    on_platform(platform)
    monkeypatch.delenv("QTWEBENGINE_DISABLE_SANDBOX", raising=False)
    session = stub_session()

    assert launcher.open_window(session) is True

    title, options = gui.created
    assert title == "STAT — Smart Test Adaptation Tool"
    assert 'id="bar"' in options["html"]
    assert gui.backend == backend
    assert gui.start_options == {"private_mode": False}  # keeps the chosen theme
    assert webview.settings["ALLOW_DOWNLOADS"] is True
    assert gui.window.scripts == [f"show({json.dumps('Downloading \"model\" (5%)')}, 5)"]
    assert gui.window.urls == ["http://127.0.0.1:1"]
    assert gui.window.events.closed == [session.pull.cancel]
    sandbox = os.environ.get("QTWEBENGINE_DISABLE_SANDBOX")
    assert sandbox == ("1" if platform == "linux" else None)


def test_chosen_sandbox_setting_is_kept(monkeypatch, on_platform, gui):
    on_platform("linux")
    monkeypatch.setenv("QTWEBENGINE_DISABLE_SANDBOX", "0")

    launcher.open_window(stub_session())

    assert os.environ["QTWEBENGINE_DISABLE_SANDBOX"] == "0"


def test_sandbox_is_disabled_before_qt_is_tried(monkeypatch, on_platform, capsys):
    on_platform("linux")
    monkeypatch.delenv("QTWEBENGINE_DISABLE_SANDBOX", raising=False)
    seen = []
    monkeypatch.setattr(
        launcher,
        "qt_starts",
        lambda: seen.append(os.environ.get("QTWEBENGINE_DISABLE_SANDBOX")) and False,
    )
    monkeypatch.setattr(
        webview, "create_window", lambda *a, **k: pytest.fail("window created")
    )

    assert launcher.open_window(stub_session()) is False
    assert seen == ["1"]
    assert "Qt could not start" in capsys.readouterr().err


def test_missing_webview_backend_is_reported(monkeypatch, gui, capsys):
    def start(function, args, gui, **options):
        raise webview.WebViewException("You must have either QT or GTK")

    monkeypatch.setattr(webview, "start", start)

    assert launcher.open_window(stub_session()) is False
    assert "QT or GTK" in capsys.readouterr().err


def test_closed_window_loads_nothing():
    session, window = stub_session(), FakeWindow()
    session.pull.cancel()

    launcher.load_window(window, session)

    assert window.urls == []


def test_startup_error_is_shown_and_kept(capsys):
    session, window = stub_session(), FakeWindow()

    def fail(progress):
        raise RuntimeError("no server")

    session.start = fail
    launcher.load_window(window, session)

    assert str(session.error) == "no server"
    assert "STAT could not start: no server" in window.scripts[-1]
    assert window.urls == []


def test_progress_survives_a_destroyed_window():
    session, window = stub_session(), FakeWindow()

    def gone(script):
        raise webview.WebViewException("destroyed")

    window.run_js = gone
    launcher.load_window(window, session)

    assert window.urls == ["http://127.0.0.1:1"]


@pytest.mark.parametrize(("code", "works"), [(0, True), (-6, False)])
def test_qt_is_probed_in_a_child_process(monkeypatch, code, works):
    commands = []

    def run(command, **options):
        commands.append(command)
        return SimpleNamespace(returncode=code, stderr=b"no platform plugin")

    monkeypatch.setattr(subprocess, "run", run)

    assert launcher.qt_starts() is works
    assert commands == [[sys.executable, "-c", launcher.QT_PROBE]]


def test_hanging_qt_probe_counts_as_failure(monkeypatch):
    def run(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(subprocess, "run", run)

    assert launcher.qt_starts() is False


def test_chromium_browser_opens_an_app_window(monkeypatch, spawned):
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/brave" if name == "brave" else None
    )
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: pytest.fail("tab"))

    launcher.open_browser("http://127.0.0.1:1")

    assert spawned == [(["/bin/brave", "--app=http://127.0.0.1:1"], {})]


def test_edge_is_found_in_program_files(monkeypatch, on_platform, tmp_path):
    edge = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge.parent.mkdir(parents=True)
    edge.touch()
    on_platform("win32")
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda name: None)

    assert launcher.app_browser() == str(edge)


@pytest.mark.parametrize("browser", [None, "/broken/chromium"])
def test_default_browser_is_the_last_resort(monkeypatch, browser):
    def popen(command):
        raise OSError("cannot execute")

    opened = []
    monkeypatch.setattr(launcher, "app_browser", lambda: browser)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)

    launcher.open_browser("http://127.0.0.1:1")

    assert opened == ["http://127.0.0.1:1"]


# --- whole launch, with a real web server ---


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """The launcher around a real app, on a free port, with a fake Ollama process."""
    app = create_app(get_profiler(), FakeOllama(), tmp_path / "study.db")
    ollama = FakeProcess()
    monkeypatch.setattr(launcher, "app", app)
    monkeypatch.setattr(launcher, "PORT", free_port())
    monkeypatch.setattr(launcher, "ensure_environment", lambda progress, pull: ollama)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    return app, ollama


def in_window(monkeypatch, visit):
    """Replace the native window: start the session, then visit its address."""

    def window(session):
        visit(session.start(silent))
        return True

    monkeypatch.setattr(launcher, "open_window", window)


def test_closing_the_window_stops_the_server_and_ollama(monkeypatch, launch):
    app, ollama = launch
    seen = []
    in_window(
        monkeypatch,
        lambda url: seen.append((url, httpx.get(url, trust_env=False).status_code)),
    )

    launcher.main([])

    url = f"http://127.0.0.1:{launcher.PORT}"
    assert seen == [(url, 200)]
    assert ollama.terminated
    assert app.state.quit is None and app.state.lan_url is None
    with pytest.raises(httpx.ConnectError):
        httpx.get(url, trust_env=False)


def test_session_starts_only_once(monkeypatch, launch):
    runs = []
    monkeypatch.setattr(
        launcher, "ensure_environment", lambda progress, pull: runs.append(1)
    )
    session = launcher.Session(lan=False)
    try:
        assert session.start(silent) == session.start(silent)
    finally:
        session.close()

    assert runs == [1]


def test_closing_during_provisioning_starts_no_server(monkeypatch, launch):
    _, ollama = launch

    def closed_meanwhile(progress, pull):
        pull.cancel()
        return ollama

    monkeypatch.setattr(launcher, "ensure_environment", closed_meanwhile)
    session = launcher.Session(lan=False)

    assert session.start(silent) is None
    assert session.start(silent) is None
    session.close()

    assert session.server is None and ollama.terminated


def test_ollama_started_by_someone_else_is_not_terminated(monkeypatch, launch):
    monkeypatch.setattr(launcher, "ensure_environment", lambda progress, pull: None)
    monkeypatch.setattr(launcher, "stop", lambda process: pytest.fail("terminated"))
    in_window(monkeypatch, lambda url: None)

    launcher.main([])


def test_browser_fallback_serves_until_quit(monkeypatch, launch):
    _, ollama = launch
    opened = []

    def browser(url):
        opened.append(url)
        page = httpx.get(url, trust_env=False).text
        assert "Quit STAT" in page
        httpx.post(f"{url}/quit", headers={"X-STAT-Quit": "1"}, trust_env=False)

    monkeypatch.setattr(launcher, "open_window", lambda session: False)
    monkeypatch.setattr(launcher, "open_browser", browser)

    launcher.main([])

    assert opened == [f"http://127.0.0.1:{launcher.PORT}"]
    assert ollama.terminated


def test_lan_flag_serves_the_network_and_shows_the_address(monkeypatch, launch):
    app, _ = launch
    bound, pages = [], []
    bind = launcher.bind_socket

    def local_bind(host):
        bound.append(host)
        return bind("127.0.0.1")  # tests must not listen on the network

    monkeypatch.setattr(launcher, "bind_socket", local_bind)
    monkeypatch.setattr(launcher, "lan_address", lambda: "192.168.1.2")
    in_window(
        monkeypatch,
        lambda url: pages.append(httpx.get(url, trust_env=False).text),
    )

    launcher.main(["--lan"])

    address = f"http://192.168.1.2:{launcher.PORT}"
    assert bound == ["0.0.0.0"]
    assert app.state.lan_url == address
    assert address in pages[0]


def test_failed_server_start_still_terminates_ollama(monkeypatch, launch):
    _, ollama = launch

    def never_ready(url, thread):
        raise RuntimeError("STAT's web server did not start.")

    monkeypatch.setattr(launcher, "wait_until_ready", never_ready)
    in_window(monkeypatch, lambda url: None)

    with pytest.raises(RuntimeError):
        launcher.main([])

    assert ollama.terminated


def test_error_inside_the_window_ends_with_that_error(monkeypatch, launch):
    def window(session):
        session.error = RuntimeError("broken")
        return True

    monkeypatch.setattr(launcher, "open_window", window)

    with pytest.raises(RuntimeError, match="broken"):
        launcher.main([])


# --- desktop shortcut ---


@pytest.fixture(scope="module")
def installer():
    path = ROOT / "scripts" / "install_desktop_entry.py"
    spec = importlib.util.spec_from_file_location("install_desktop_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_linux_entry_starts_stat_without_a_terminal(installer, tmp_path):
    python = Path("/opt/my stat/.venv/bin/python")
    path = installer.install("linux", tmp_path, {}, python)

    assert installer.install("linux", tmp_path, {}, python) == path
    assert path == tmp_path / ".local/share/applications/stat.desktop"
    entry = path.read_text(encoding="utf-8")
    assert f'Exec="{python}" -m thesis_tool.launcher\n' in entry
    assert "Name=STAT\n" in entry and "Terminal=false\n" in entry
    icon = Path(entry.split("Icon=")[1].splitlines()[0])
    assert icon.name == "stat-icon.svg" and icon.is_file()


def test_linux_entry_respects_xdg_data_home(installer, tmp_path):
    path = installer.install(
        "linux", tmp_path, {"XDG_DATA_HOME": str(tmp_path / "xdg")}, Path("/py")
    )

    assert path == tmp_path / "xdg" / "applications" / "stat.desktop"


def test_windows_shortcut_targets_the_windowless_command(
    monkeypatch, installer, tmp_path
):
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return SimpleNamespace(stdout="C:/Users/é/Desktop/STAT.lnk\r\n")

    monkeypatch.setattr(installer.subprocess, "run", run)
    python = tmp_path / "venv" / "python.exe"

    path = installer.install("win32", tmp_path, {"PATH": "p"}, python)

    assert path == Path("C:/Users/é/Desktop/STAT.lnk")
    ((command, options),) = calls
    assert command[0] == "powershell" and "WScript.Shell" in command[-1]
    assert options["env"]["PATH"] == "p" and options["check"] is True
    assert options["env"]["STAT_TARGET"] == str(python.with_name("stat-gui.exe"))
    assert options["env"]["STAT_DIRECTORY"] == str(ROOT)


@pytest.mark.parametrize(
    "failure",
    [FileNotFoundError("powershell"), subprocess.CalledProcessError(1, "powershell")],
)
def test_windows_falls_back_to_a_script(monkeypatch, installer, tmp_path, failure):
    def run(command, **options):
        raise failure

    monkeypatch.setattr(installer.subprocess, "run", run)
    (tmp_path / "Desktop").mkdir()
    python = tmp_path / "venv" / "python.exe"

    path = installer.install("win32", tmp_path, {}, python)

    assert path == tmp_path / "Desktop" / "STAT.vbs"
    script = path.read_text(encoding="utf-16")
    target = python.with_name("stat-gui.exe")
    assert f'shell.Run """{target}""", 1, False' in script


def test_macos_gets_an_application_bundle(installer, tmp_path):
    python = Path("/opt/my stat/.venv/bin/python")

    bundle = installer.install("darwin", tmp_path, {}, python)

    assert installer.install("darwin", tmp_path, {}, python) == bundle
    assert bundle == tmp_path / "Applications" / "STAT.app"
    contents = bundle / "Contents"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    script = contents / "MacOS" / info["CFBundleExecutable"]
    assert f"exec '{python}' -m thesis_tool.launcher\n" in script.read_text(
        encoding="utf-8"
    )
    if os.name == "posix":
        assert os.access(script, os.X_OK)


def test_unsupported_platform_is_refused(installer, tmp_path):
    with pytest.raises(SystemExit, match="stat-app"):
        installer.install("freebsd14", tmp_path, {}, Path("/py"))


# --- first-run scripts ---

FAKE_UV = '#!/bin/sh\necho "uv $*" >> "$LOG"\n'


def executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(os.name != "posix", reason="setup.sh is for Linux and macOS")
@pytest.mark.parametrize("has_uv", [True, False])
def test_setup_script_installs_uv_only_when_missing(tmp_path, has_uv):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("sh", "dirname", "mkdir", "cp", "chmod"):
        (tools / name).symlink_to(shutil.which(name))
    (tmp_path / "uv.template").write_text(FAKE_UV, encoding="utf-8")
    # Astral's installer, as downloaded: it puts uv in ~/.local/bin.
    executable(
        tools / "curl",
        '#!/bin/sh\necho "curl $*" >> "$LOG"\n'
        "echo 'mkdir -p \"$HOME/.local/bin\"; "
        'cp "$TEMPLATE" "$HOME/.local/bin/uv"; chmod +x "$HOME/.local/bin/uv"\'\n',
    )
    if has_uv:
        executable(tools / "uv", FAKE_UV)
    log = tmp_path / "log"

    subprocess.run(
        [str(tools / "sh"), str(ROOT / "setup.sh")],
        env={
            "PATH": str(tools),
            "HOME": str(tmp_path / "home"),
            "LOG": str(log),
            "TEMPLATE": str(tmp_path / "uv.template"),
        },
        check=True,
        capture_output=True,
    )

    install = [] if has_uv else ["curl -LsSf https://astral.sh/uv/install.sh"]
    assert log.read_text(encoding="utf-8").splitlines() == install + [
        "uv sync",
        "uv run python scripts/install_desktop_entry.py",
        "uv run stat-app",
    ]


def test_windows_setup_runs_the_same_steps():
    script = (ROOT / "setup.ps1").read_text(encoding="ascii")
    steps = [
        "Get-Command uv",
        "https://astral.sh/uv/install.ps1",
        "uv sync",
        "uv run python scripts/install_desktop_entry.py",
        "stat-gui.exe",
    ]

    positions = [script.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "setup.ps1" in (ROOT / "setup.bat").read_text(encoding="ascii")
