import socket
import threading

import httpx
import pytest

from thesis_tool import startup

QUIT = {"X-STAT-Quit": "1"}


@pytest.fixture
def shown():
    """A running startup page, a client for it and whether it asked to cancel."""
    cancelled = threading.Event()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        with startup.StartupPage(sock, cancelled.set) as page:
            with httpx.Client(base_url=url, trust_env=False) as client:
                yield page, client, cancelled


@pytest.mark.parametrize("path", ["/", "/?record_id=1"])
def test_every_address_shows_the_uncached_startup_page(shown, path):
    _, client, _ = shown

    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert 'id="bar"' in response.text and "Quit STAT" in response.text


def test_status_follows_the_latest_progress(shown):
    page, client, _ = shown

    page.show("Downloading the model", 25)

    response = client.get("/startup")
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "message": "Downloading the model",
        "percent": 25,
        "failed": False,
        "can_quit": True,
    }


def test_quit_cancels_the_download(shown):
    page, client, cancelled = shown

    assert client.post("/quit", headers=QUIT).status_code == 200

    assert cancelled.wait(5) and page.quit.is_set()


@pytest.mark.parametrize(("path", "headers"), [("/quit", {}), ("/other", QUIT)])
def test_only_the_quit_button_can_quit(shown, path, headers):
    page, client, cancelled = shown

    assert client.post(path, headers=headers).status_code == 403

    assert not page.quit.is_set() and not cancelled.is_set()


def test_other_devices_cannot_quit(monkeypatch, shown):
    page, client, cancelled = shown
    monkeypatch.setattr(startup, "LOCAL_CLIENTS", set())

    assert client.get("/startup").json()["can_quit"] is False
    assert client.post("/quit", headers=QUIT).status_code == 403
    assert not page.quit.is_set() and not cancelled.is_set()


def test_socket_keeps_listening_for_the_next_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        with startup.StartupPage(sock, lambda: None):
            pass

        # Queued until STAT's own server accepts it: no "connection refused".
        socket.create_connection(sock.getsockname(), timeout=2).close()
