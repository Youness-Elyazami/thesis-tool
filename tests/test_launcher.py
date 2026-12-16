import importlib.util
import os
import plistlib
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import suppress
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import httpx
import pytest
import spacy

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


def test_project_needs_no_window_toolkit_or_browser_engine():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"] for package in lock["package"]}
    toolkits = ("pywebview", "pyqt", "pyside", "qtpy")

    assert not [name for name in locked if name.startswith(toolkits)]


def test_spacy_model_is_pinned_to_the_wheel_for_the_installed_spacy():
    version = ".".join(spacy.__version__.split(".")[:2]) + ".0"
    # A direct reference, so `uv sync` and pip alike install the model without `spacy download`.
    [source] = [
        requirement.split(" @ ", 1)[1]
        for requirement in PROJECT["project"]["dependencies"]
        if requirement.startswith("en-core-web-sm @ ")
    ]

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


def test_answering_remote_server_skips_the_local_one(
    monkeypatch, ollama_server, installers, spawned
):
    monkeypatch.setattr(launcher, "find_ollama", lambda: pytest.fail("searched"))

    assert launcher.ensure_environment(silent) is None
    assert spawned == [] and installers == []
    assert ollama_models.OLLAMA_URL == ollama_server.url


def test_silent_remote_server_falls_back_to_this_computer(monkeypatch, spawned):
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", "http://gpu-box:11434")
    answers(monkeypatch, None, None, None, set())
    monkeypatch.setattr(launcher, "find_ollama", lambda: "/bin/ollama")
    updates = []

    assert isinstance(
        launcher.start_ollama(lambda *u: updates.append(u)), FakeProcess
    )

    assert "No Ollama server answers at http://gpu-box:11434" in updates[0][0]
    assert ollama_models.OLLAMA_URL == ollama_models.DEFAULT_URL
    assert spawned[0][0] == ["/bin/ollama", "serve"]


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


# --- port ---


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


# --- whole launch, with a real web server ---


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """The launcher around a real app, on a free port, with a fake Ollama process."""
    app = create_app(get_profiler(), FakeOllama(), tmp_path / "study.db")
    ollama = FakeProcess()
    monkeypatch.setattr(launcher, "app", app)
    monkeypatch.setattr(launcher, "PORT", free_port())
    monkeypatch.setattr(launcher, "ensure_environment", lambda progress, pull: ollama)
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: True)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    return app, ollama


def while_serving(monkeypatch, action):
    """Run action, in the launcher's thread, as soon as STAT itself answers."""
    ready = launcher.wait_until_ready

    def then(url, thread):
        ready(url, thread)
        action(url)

    monkeypatch.setattr(launcher, "wait_until_ready", then)


def in_browser(monkeypatch, visit):
    """Stand in for the default browser, which loads pages beside the launcher."""
    monkeypatch.setattr(
        launcher.webbrowser,
        "open",
        lambda url: threading.Thread(target=visit, args=(url,), daemon=True).start(),
    )


def stat_url() -> str:
    return f"http://127.0.0.1:{launcher.PORT}"


def get(url: str) -> httpx.Response:
    return httpx.get(url, trust_env=False)


def press_quit(url: str) -> None:
    httpx.post(f"{url}/quit", headers={"X-STAT-Quit": "1"}, trust_env=False)


def assert_stopped(ollama) -> None:
    assert ollama.terminated
    with pytest.raises(httpx.ConnectError):
        get(stat_url())


def test_startup_page_reports_progress_then_hands_over_to_stat(monkeypatch, launch):
    app, ollama = launch
    reported = threading.Event()
    statuses, pages = [], []

    def provision(progress, pull):
        progress("Downloading qwen3.5:4b (25%)", 25)
        assert reported.wait(5)
        return ollama

    def browser(url):  # what the startup page's script does
        try:
            pages.append(get(url).text)
            while (response := get(f"{url}/startup")).status_code == 200:
                statuses.append(response.json())
                if response.json()["percent"] == 25:
                    reported.set()
                time.sleep(0.02)
            statuses.append(response.status_code)
            pages.append(get(url).text)
        finally:
            press_quit(url)

    monkeypatch.setattr(launcher, "ensure_environment", provision)
    in_browser(monkeypatch, browser)

    launcher.main([])

    assert 'id="bar"' in pages[0]
    assert "Downloading qwen3.5:4b (25%)" in [s["message"] for s in statuses[:-1]]
    assert statuses[-1] == 404  # STAT itself answers, so the page reloads
    assert ">Quit STAT</button>" in pages[1] and 'id="bar"' not in pages[1]
    assert app.state.lan_url is None
    assert_stopped(ollama)


def test_browser_opens_before_anything_is_installed(monkeypatch, launch):
    order = []

    def provision(progress, pull):
        order.append("provision")

    monkeypatch.setattr(launcher, "ensure_environment", provision)
    monkeypatch.setattr(launcher.webbrowser, "open", order.append)
    while_serving(monkeypatch, press_quit)

    launcher.main([])

    assert order == [stat_url(), "provision"]


def test_quit_during_startup_cancels_the_download_and_starts_nothing(
    monkeypatch, launch
):
    _, ollama = launch

    def provision(progress, pull):
        press_quit(stat_url())
        assert pull.cancelled.wait(5)
        return ollama

    monkeypatch.setattr(launcher, "ensure_environment", provision)
    monkeypatch.setattr(
        launcher, "wait_until_ready", lambda url, thread: pytest.fail("served")
    )

    launcher.main([])

    assert_stopped(ollama)


def test_fatal_startup_error_stays_on_the_page_until_quit(monkeypatch, launch):
    seen = []

    def provision(progress, pull):
        raise launcher.SetupError("No spaCy model.")

    def browser(url):
        try:
            while not (status := get(f"{url}/startup").json())["failed"]:
                time.sleep(0.02)
            time.sleep(0.7)  # still served after the failure
            seen.append((status["message"], get(url).status_code))
        finally:
            press_quit(url)

    monkeypatch.setattr(launcher, "ensure_environment", provision)
    in_browser(monkeypatch, browser)

    with pytest.raises(launcher.SetupError):
        launcher.main([])

    assert seen == [("STAT could not start: No spaCy model.", 200)]


def test_server_keeps_running_until_it_is_asked_to_stop(monkeypatch, launch):
    seen = []

    def use_then_quit(url):
        time.sleep(0.7)  # longer than one wait of the launcher
        seen.append(get(url).status_code)
        press_quit(url)

    while_serving(
        monkeypatch,
        lambda url: threading.Thread(target=use_then_quit, args=(url,)).start(),
    )

    launcher.main([])

    assert seen == [200]


def test_quit_does_not_wait_forever_for_a_model_call(monkeypatch, launch):
    app, ollama = launch
    entered, release = threading.Event(), threading.Event()

    @app.get("/slow")
    def slow():
        entered.set()
        release.wait(30)

    def request(url):
        with suppress(httpx.HTTPError):
            httpx.get(f"{url}/slow", timeout=30, trust_env=False)

    def quit_during_a_call(url):
        threading.Thread(target=request, args=(url,), daemon=True).start()
        assert entered.wait(5)
        press_quit(url)

    while_serving(monkeypatch, quit_during_a_call)
    monkeypatch.setattr(launcher, "SHUTDOWN_TIMEOUT_S", 0.2)
    started = time.monotonic()
    try:
        launcher.main([])
    finally:
        release.set()

    assert time.monotonic() - started < 10
    assert ollama.terminated


def test_ctrl_c_stops_the_server_and_ollama(monkeypatch, launch):
    _, ollama = launch

    def interrupt(url):
        raise KeyboardInterrupt

    while_serving(monkeypatch, interrupt)

    launcher.main([])

    assert_stopped(ollama)


def test_termination_stops_the_server_and_ollama(monkeypatch, launch):
    _, ollama = launch
    handlers = {}
    monkeypatch.setattr(launcher.signal, "signal", handlers.__setitem__)
    while_serving(
        monkeypatch, lambda url: handlers[signal.SIGTERM](signal.SIGTERM, None)
    )

    with pytest.raises(SystemExit):
        launcher.main([])

    assert_stopped(ollama)


def test_interrupted_provisioning_starts_no_server(monkeypatch, launch):
    def interrupt(progress, pull):
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher, "ensure_environment", interrupt)
    monkeypatch.setattr(
        launcher, "wait_until_ready", lambda url, thread: pytest.fail("served")
    )

    launcher.main([])

    with pytest.raises(httpx.ConnectError):
        get(stat_url())


def test_ollama_started_by_someone_else_is_not_terminated(monkeypatch, launch):
    monkeypatch.setattr(launcher, "ensure_environment", lambda progress, pull: None)
    monkeypatch.setattr(launcher, "stop", lambda process: pytest.fail("terminated"))
    while_serving(monkeypatch, press_quit)

    launcher.main([])


def test_lan_flag_serves_the_network_and_shows_the_address(monkeypatch, launch):
    app, _ = launch
    bound, pages = [], []
    bind = launcher.bind_socket

    def local_bind(host):
        bound.append(host)
        return bind("127.0.0.1")  # tests must not listen on the network

    def look(url):
        pages.append(get(url).text)
        press_quit(url)

    monkeypatch.setattr(launcher, "bind_socket", local_bind)
    monkeypatch.setattr(launcher, "lan_address", lambda: "192.168.1.2")
    while_serving(monkeypatch, look)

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

    with pytest.raises(RuntimeError):
        launcher.main([])

    assert_stopped(ollama)


# --- desktop shortcut ---


@pytest.fixture(scope="module")
def installer():
    path = ROOT / "scripts" / "install_desktop_entry.py"
    spec = importlib.util.spec_from_file_location("install_desktop_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_linux_entry_starts_stat_without_a_terminal(installer, tmp_path):
    python = PurePosixPath("/opt/my stat/.venv/bin/python")  # as Linux writes it
    path = installer.install("linux", tmp_path, {}, python)

    assert installer.install("linux", tmp_path, {}, python) == path
    assert path == tmp_path / ".local/share/applications/stat.desktop"
    entry = path.read_text(encoding="utf-8")
    assert f'Exec="{python}" -m thesis_tool.launcher\n' in entry
    assert "Name=STAT — Smart Text Adaptation Tool\n" in entry and "Terminal=false\n" in entry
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
    icon = Path(options["env"]["STAT_ICON"])
    assert icon == ROOT / "src" / "thesis_tool" / "static" / "stat.ico"
    assert '$link.IconLocation = "$env:STAT_ICON,0"' in command[-1]
    assert "foreach ($folder in 'Programs', 'Desktop')" in command[-1]


def test_windows_icon_holds_every_shell_size():
    data = (ROOT / "src" / "thesis_tool" / "static" / "stat.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<3H", data)
    assert (reserved, kind) == (0, 1)

    sizes = []
    for index in range(count):
        width, height, _, _, _, bits, length, offset = struct.unpack_from(
            "<4B2H2I", data, 6 + 16 * index
        )
        assert width == height and bits == 32
        assert length and offset + length <= len(data)
        sizes.append(width or 256)  # the format writes 256 as 0
    assert sizes == [16, 24, 32, 48, 256]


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
CORPORA_STEP = "from thesis_tool.profiler import download_corpora; download_corpora()"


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
        f"uv run python -c {CORPORA_STEP}",
        "uv run python scripts/install_desktop_entry.py",
        "uv run stat-app",
    ]


def test_windows_setup_runs_the_same_steps():
    script = (ROOT / "setup.ps1").read_text(encoding="ascii")
    steps = [
        "Get-Command uv",
        "https://astral.sh/uv/install.ps1",
        "uv sync",
        CORPORA_STEP,
        "uv run python scripts/install_desktop_entry.py",
        "stat-gui.exe",
    ]

    positions = [script.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "setup.ps1" in (ROOT / "setup.bat").read_text(encoding="ascii")
