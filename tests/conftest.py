import pytest

from fakes import OllamaServer
from thesis_tool import ollama_models


@pytest.fixture
def ollama_server(monkeypatch):
    """A fake Ollama with the default model installed, in place of the local one."""
    server = OllamaServer({"qwen3.5:4b"})
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", server.url)
    yield server
    server.close()
