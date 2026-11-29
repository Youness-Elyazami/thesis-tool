import importlib.util
import socket
import subprocess
import tomllib
from pathlib import Path

import httpx
import pytest
import webview

from fakes import FakeOllama
from thesis_tool import launcher
from thesis_tool.app import create_app
from thesis_tool.profiler import get_profiler

ROOT = Path(__file__).resolve().parents[1]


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


def test_project_registers_the_stat_app_command():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]

    assert project["scripts"]["stat-app"] == "thesis_tool.launcher:main"
    assert any(d.startswith("pywebview") for d in project["dependencies"])


# --- Ollama ---


@pytest.fixture
def spawned(monkeypatch):
    calls = []

    def popen(command, **options):
        calls.append((command, options))
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


def test_running_ollama_is_left_alone(monkeypatch, spawned):
    with socket.socket() as ollama:
        ollama.bind(("127.0.0.1", 0))
        ollama.listen()
        monkeypatch.setattr(launcher, "OLLAMA_PORT", ollama.getsockname()[1])

        assert launcher.start_ollama() is None

    assert spawned == []


@pytest.mark.parametrize(
    ("platform", "option", "value"),
    [("linux", "start_new_session", True), ("win32", "creationflags", 0x08000000)],
)
def test_missing_ollama_server_is_spawned_detached(
    monkeypatch, spawned, platform, option, value
):
    monkeypatch.setattr(launcher, "OLLAMA_PORT", free_port())
    monkeypatch.setattr(launcher.sys, "platform", platform)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    assert isinstance(launcher.start_ollama(), FakeProcess)

    ((command, options),) = spawned
    assert command == ["ollama", "serve"]
    assert options[option] == value
    assert options["stdout"] == options["stderr"] == subprocess.DEVNULL


def test_uninstalled_ollama_does_not_stop_the_launch(monkeypatch):
    def popen(command, **options):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(launcher, "OLLAMA_PORT", free_port())
    monkeypatch.setattr(subprocess, "Popen", popen)

    assert launcher.start_ollama() is None


# --- port and window ---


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


def test_native_window_is_titled_and_allows_downloads(monkeypatch):
    shown = []
    monkeypatch.setattr(
        webview, "create_window", lambda *args, **kwargs: shown.append(args)
    )
    monkeypatch.setattr(webview, "start", lambda: None)

    assert launcher.open_window("http://127.0.0.1:1") is True

    assert shown == [("STAT — Smart Test Adaptation Tool", "http://127.0.0.1:1")]
    assert webview.settings["ALLOW_DOWNLOADS"] is True


def test_missing_webview_backend_is_reported(monkeypatch, capsys):
    def start():
        raise webview.WebViewException("You must have either QT or GTK")

    monkeypatch.setattr(webview, "create_window", lambda *args, **kwargs: None)
    monkeypatch.setattr(webview, "start", start)

    assert launcher.open_window("http://127.0.0.1:1") is False
    assert "QT or GTK" in capsys.readouterr().err


# --- whole launch, with a real web server ---


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """The launcher around a real app, on a free port, with a fake Ollama process."""
    app = create_app(get_profiler(), FakeOllama(), tmp_path / "study.db")
    ollama = FakeProcess()
    monkeypatch.setattr(launcher, "app", app)
    monkeypatch.setattr(launcher, "PORT", free_port())
    monkeypatch.setattr(launcher, "start_ollama", lambda: ollama)
    return app, ollama


def test_window_opens_once_the_server_answers_and_closing_it_cleans_up(
    monkeypatch, launch
):
    app, ollama = launch
    seen = []

    def window(url):
        seen.append((url, httpx.get(url, trust_env=False).status_code))
        return True

    monkeypatch.setattr(launcher, "open_window", window)

    launcher.main([])

    url = f"http://127.0.0.1:{launcher.PORT}"
    assert seen == [(url, 200)]
    assert ollama.terminated
    assert app.state.quit is None and app.state.lan_url is None
    with pytest.raises(httpx.ConnectError):
        httpx.get(url, trust_env=False)


def test_ollama_started_by_someone_else_is_not_terminated(monkeypatch, launch):
    monkeypatch.setattr(launcher, "start_ollama", lambda: None)
    monkeypatch.setattr(launcher, "open_window", lambda url: True)
    monkeypatch.setattr(launcher, "stop", lambda process: pytest.fail("terminated"))

    launcher.main([])


def test_browser_fallback_serves_until_quit(monkeypatch, launch):
    _, ollama = launch
    opened = []

    def browser(url):
        opened.append(url)
        page = httpx.get(url, trust_env=False).text
        assert "Quit STAT" in page
        httpx.post(f"{url}/quit", headers={"X-STAT-Quit": "1"}, trust_env=False)
        return True

    monkeypatch.setattr(launcher, "open_window", lambda url: False)
    monkeypatch.setattr(launcher.webbrowser, "open", browser)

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
    monkeypatch.setattr(
        launcher,
        "open_window",
        lambda url: pages.append(httpx.get(url, trust_env=False).text) or True,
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

    with pytest.raises(RuntimeError):
        launcher.main([])

    assert ollama.terminated


# --- desktop shortcut ---


@pytest.fixture(scope="module")
def installer():
    path = ROOT / "scripts" / "install_desktop_entry.py"
    spec = importlib.util.spec_from_file_location("install_desktop_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_linux_entry_starts_stat_without_a_terminal(installer, tmp_path):
    path = installer.install(
        "linux", tmp_path, {}, Path("/opt/my stat/.venv/bin/python")
    )

    assert path == tmp_path / ".local/share/applications/stat.desktop"
    entry = path.read_text(encoding="utf-8")
    assert 'Exec="/opt/my stat/.venv/bin/python" -m thesis_tool.launcher\n' in entry
    assert "Name=STAT\n" in entry and "Terminal=false\n" in entry
    icon = Path(entry.split("Icon=")[1].splitlines()[0])
    assert icon.name == "stat-icon.svg" and icon.is_file()


def test_linux_entry_respects_xdg_data_home(installer, tmp_path):
    path = installer.install(
        "linux", tmp_path, {"XDG_DATA_HOME": str(tmp_path / "xdg")}, Path("/py")
    )

    assert path == tmp_path / "xdg" / "applications" / "stat.desktop"


def test_windows_script_runs_pythonw_silently(installer, tmp_path):
    (tmp_path / "Desktop").mkdir()
    python = tmp_path / "venv" / "python.exe"

    path = installer.install("win32", tmp_path, {}, python)

    assert path == tmp_path / "Desktop" / "STAT.vbs"
    script = path.read_text(encoding="utf-16")
    pythonw = python.with_name("pythonw.exe")
    assert f'shell.Run """{pythonw}"" -m thesis_tool.launcher", 1, False' in script


def test_unsupported_platform_is_refused(installer, tmp_path):
    with pytest.raises(SystemExit, match="stat-app"):
        installer.install("darwin", tmp_path, {}, Path("/py"))
