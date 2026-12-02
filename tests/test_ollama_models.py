import threading
import time

import pytest

from thesis_tool import ollama_models
from thesis_tool.ollama_models import ModelDownloads, ModelPull, PullError


def wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_installed_models_are_listed(ollama_server):
    assert ollama_models.installed_models() == {"qwen3.5:4b"}


@pytest.mark.parametrize(
    ("typed", "url"),
    [
        ("gpu-box", "http://gpu-box:11434"),
        (" 100.64.0.7:8080/ ", "http://100.64.0.7:8080"),
        ("http://gpu-box:11434", "http://gpu-box:11434"),
        ("https://gpu.example.ts.net", "https://gpu.example.ts.net"),
        ("[::1]", "http://[::1]:11434"),
    ],
)
def test_server_addresses_are_normalised(typed, url):
    assert ollama_models.normalize_url(typed) == url


@pytest.mark.parametrize(
    ("typed", "url"),
    [
        ("http://localhost:1234/v1", "http://localhost:1234/v1"),
        ("gpu-box:8000/v1/", "http://gpu-box:8000/v1"),
    ],
)
def test_openai_compatible_addresses_keep_their_v1_path(typed, url):
    assert ollama_models.normalize_url(typed) == url
    assert ollama_models.is_openai(url)
    assert not ollama_models.is_openai("http://gpu-box:11434")


def test_openai_servers_list_models_from_v1_models(ollama_server):
    ollama_server.openai = True

    assert ollama_models.installed_models(ollama_server.url + "/v1") == {"qwen3.5:4b"}
    assert ollama_models.installed_models(ollama_server.url) is None  # no /api/tags


def test_a_non_ollama_address_resolves_to_its_v1_endpoint(ollama_server):
    assert ollama_models.resolve(ollama_server.url) == ollama_server.url
    ollama_server.openai = True
    assert ollama_models.resolve(ollama_server.url) == ollama_server.url + "/v1"
    assert ollama_models.resolve("http://127.0.0.1:9") is None


@pytest.mark.parametrize(
    "typed",
    ["", "ftp://gpu", "gpu/v2", "gpu/v1/models", "http://", "gpu box", "gpu:99999", "gpu/api", "me@gpu", "gpu?x=1"],
)
def test_unusable_server_addresses_are_rejected(typed):
    with pytest.raises(ValueError):
        ollama_models.normalize_url(typed)


@pytest.mark.parametrize(
    ("value", "url"),
    [
        (None, "http://127.0.0.1:11434"),
        ("  ", "http://127.0.0.1:11434"),
        ("gpu-box", "http://gpu-box:11434"),
    ],
)
def test_server_comes_from_the_environment(monkeypatch, value, url):
    if value is None:
        monkeypatch.delenv("STAT_OLLAMA_URL", raising=False)
    else:
        monkeypatch.setenv("STAT_OLLAMA_URL", value)

    assert ollama_models._configured_url() == url


def test_bad_environment_value_falls_back_with_a_warning(monkeypatch):
    monkeypatch.setenv("STAT_OLLAMA_URL", "ftp://gpu")

    with pytest.warns(UserWarning, match="STAT_OLLAMA_URL"):
        assert ollama_models._configured_url() == ollama_models.DEFAULT_URL


def test_silent_ollama_is_reported_as_unknown(monkeypatch):
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", "http://127.0.0.1:9")

    assert ollama_models.installed_models() is None


def test_pull_streams_status_and_percentage_once_per_change(ollama_server):
    ollama_server.pull_lines.insert(2, ollama_server.pull_lines[1])
    seen = []

    assert ModelPull("qwen3.5:9b").run(lambda *update: seen.append(update)) is True

    assert seen == [
        ("pulling manifest", None),
        ("pulling abc", 25),
        ("pulling abc", 100),
        ("verifying sha256 digest", 100),
    ]
    assert ollama_server.pulled == ["qwen3.5:9b"]


def test_percentage_covers_all_layers(ollama_server):
    ollama_server.pull_lines = [
        {"status": "a", "digest": "a", "total": 300, "completed": 300},
        {"status": "b", "digest": "b", "total": 100, "completed": 0},
        {"status": "success"},
    ]
    seen = []

    ModelPull("qwen3.5:9b").run(lambda *update: seen.append(update))

    assert seen == [("a", 100), ("b", 75)]


@pytest.mark.parametrize(
    ("lines", "status", "message"),
    [
        ([{"error": "no space left"}], 200, "no space left"),
        ([{"status": "pulling manifest"}], 200, "ended the download early"),
        ([{"error": "unknown model"}], 404, "refused.*unknown model"),
    ],
)
def test_failed_pull_raises(ollama_server, lines, status, message):
    ollama_server.pull_lines, ollama_server.pull_status = lines, status

    with pytest.raises(PullError, match=message):
        ModelPull("qwen3.5:9b").run(lambda *update: None)


def test_unreachable_ollama_fails_the_pull(monkeypatch):
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", "http://127.0.0.1:9")

    with pytest.raises(PullError, match="download failed"):
        ModelPull("qwen3.5:9b").run(lambda *update: None)


def test_cancel_wakes_a_blocked_read_and_hangs_up(ollama_server):
    ollama_server.pull_lines = [{"status": "pulling manifest"}]
    ollama_server.stall = True
    pull = ModelPull("qwen3.5:9b")
    results = []
    reading = threading.Event()
    thread = threading.Thread(
        target=lambda: results.append(pull.run(lambda *update: reading.set()))
    )
    thread.start()
    assert reading.wait(5)

    pull.cancel()
    thread.join(3)

    assert not thread.is_alive() and results == [False]
    assert ollama_server.disconnected.wait(3)


def test_cancel_while_connecting_does_not_wait_for_progress(ollama_server):
    pull = ModelPull("qwen3.5:9b")
    ollama_server.before_reply = pull.cancel
    ollama_server.pull_lines, ollama_server.stall = [], True
    results = []
    thread = threading.Thread(
        target=lambda: results.append(pull.run(lambda *update: None)), daemon=True
    )

    thread.start()
    thread.join(3)

    assert results == [False]
    assert ollama_server.disconnected.wait(3)


def test_cancel_between_lines_stops_the_pull(ollama_server):
    pull = ModelPull("qwen3.5:9b")

    assert pull.run(lambda *update: pull.cancel()) is False


def test_cancelled_pull_never_connects(ollama_server):
    pull = ModelPull("qwen3.5:9b")
    pull.cancel()

    assert pull.run(lambda *update: None) is False
    assert ollama_server.pulled == []


def test_download_runs_in_the_background_until_done(ollama_server):
    downloads = ModelDownloads()

    assert downloads.start("qwen3.5:9b")
    wait_for(lambda: downloads.snapshot()["state"] == "done")

    assert downloads.snapshot() == {
        "model": "qwen3.5:9b",
        "state": "done",
        "status": "installed",
        "percent": 100,
    }
    downloads.cancel()  # dismisses the result
    assert downloads.snapshot() is None


def test_one_download_at_a_time_and_cancel_resets(ollama_server):
    ollama_server.pull_lines = ollama_server.pull_lines[:2]
    ollama_server.stall = True
    downloads = ModelDownloads()
    assert downloads.start("qwen3.5:9b")
    wait_for(lambda: downloads.snapshot()["percent"] == 25)

    assert downloads.start("qwen3.5:9b") is True  # already running
    assert downloads.start("qwen3.5:4b") is False
    downloads.cancel()

    assert downloads.snapshot() is None
    assert ollama_server.disconnected.wait(3)
    assert ollama_server.pulled == ["qwen3.5:9b"]


def test_failed_download_is_kept_and_can_be_retried(ollama_server):
    ollama_server.pull_lines = [{"error": "no space left"}]
    downloads = ModelDownloads()
    downloads.start("qwen3.5:9b")
    wait_for(lambda: downloads.snapshot()["state"] == "error")
    assert downloads.snapshot()["status"] == "no space left"

    ollama_server.pull_lines = [{"status": "success"}]

    assert downloads.start("qwen3.5:9b")
    wait_for(lambda: downloads.snapshot()["state"] == "done")


def test_replaced_download_cannot_overwrite_the_new_state(ollama_server):
    downloads = ModelDownloads()
    downloads.start("qwen3.5:9b")
    old = downloads._pull
    downloads.cancel()

    downloads._update(old, state="error")

    assert downloads.snapshot() is None
