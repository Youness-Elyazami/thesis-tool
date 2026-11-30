import pytest

from fakes import OllamaServer
from thesis_tool import ollama_models


@pytest.fixture(autouse=True)
def local_ollama(monkeypatch):
    """Tests ignore a STAT_OLLAMA_URL set in the developer's shell."""
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", ollama_models.DEFAULT_URL)


@pytest.fixture
def ollama_server(monkeypatch):
    """A fake Ollama with the default model installed, in place of the local one."""
    server = OllamaServer({"qwen3.5:4b"})
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", server.url)
    yield server
    server.close()
