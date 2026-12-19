"""Rehaul Stage 0 Part D: one model for both steps."""

import pytest

from thesis_tool.adapter import Adapter
from thesis_tool.profiler import get_profiler
from test_adapter import REWRITE, SOURCE, reply


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


from test_attempt_log import TimedOllama, app_client  # noqa: F401


# --- Part D: one model for both steps ---


class LoadingOllama(TimedOllama):
    """Also records model loads and unloads, as STAT's Ollama client offers them."""

    def __init__(self, *replies, **options):
        super().__init__(*replies, **options)
        self.events: list[tuple[str, str]] = []

    def load(self, model, timeout):
        self.events.append(("load", model))
        return {"load_duration": 0}

    def unload(self, model):
        self.events.append(("unload", model))

    def chat(self, **kwargs):
        self.events.append(("chat", kwargs["model"]))
        return super().chat(**kwargs)


OPINION = {
    "discipline": "General", "why_this_level": "Long words.",
    "suitable_for": "Upper-intermediate readers.", "suggested_keywords": [],
}  # fmt: skip


def test_step_1_asks_the_model_it_is_given(profiler):
    client = LoadingOllama(OPINION)

    Adapter(profiler, client).analyze(SOURCE, model="qwen3.5:9b")

    assert client.calls[0]["model"] == "qwen3.5:9b"


def test_a_different_step_2_model_unloads_the_step_1_model_first(profiler):
    client = LoadingOllama(OPINION, reply(REWRITE), reply(REWRITE))
    adapter = Adapter(profiler, client)

    adapter.analyze(SOURCE, model="qwen3.5:4b")
    adapter.adapt(SOURCE, "B1", False, [], "experimental_without_i_plus_1",
                  model="qwen3.5:9b")  # fmt: skip

    events = [event for event in client.events if event[0] != "load"]  # Part E
    step2 = events[events.index(("chat", "qwen3.5:4b")) + 1 :]
    assert step2[:2] == [("unload", "qwen3.5:4b"), ("chat", "qwen3.5:9b")]


def test_the_same_model_for_both_steps_is_not_unloaded(profiler):
    client = LoadingOllama(OPINION, reply(REWRITE), reply(REWRITE))
    adapter = Adapter(profiler, client)

    adapter.analyze(SOURCE, model="qwen3.5:9b")
    adapter.adapt(SOURCE, "B1", False, [], "experimental_without_i_plus_1",
                  model="qwen3.5:9b")  # fmt: skip

    assert not any(kind == "unload" for kind, _ in client.events)


@pytest.fixture
def installed(monkeypatch):
    from fakes import OllamaServer
    from thesis_tool import ollama_models

    servers = []

    def serve(*models):
        server = OllamaServer(set(models))
        servers.append(server)
        monkeypatch.setattr(ollama_models, "OLLAMA_URL", server.url)

    yield serve
    for server in servers:
        server.close()


@pytest.mark.parametrize(
    ("logged", "models", "expected"),
    [
        ([], ("qwen3.5:4b", "qwen3.5:9b"), "qwen3.5:4b"),  # nothing logged: default
        (["qwen3.5:9b"], ("qwen3.5:4b", "qwen3.5:9b"), "qwen3.5:9b"),
        (["qwen3.5:9b", "none"], ("qwen3.5:4b", "qwen3.5:9b"), "qwen3.5:9b"),  # control
        (["qwen3.5:4b", "qwen3.5:9b"], ("qwen3.5:4b", "qwen3.5:9b"), "qwen3.5:9b"),
        (["qwen3.5:9b"], ("qwen3.5:4b",), "qwen3.5:4b"),  # no longer installed
    ],
)
def test_step_1_uses_the_model_of_the_most_recent_adaptation(
    app_client, installed, logged, models, expected
):
    from thesis_tool.storage import StudyStore

    client, fake, path = app_client
    installed(*models)
    store = StudyStore(path)
    for model in logged:
        store.append({
            "event_type": "adaptation", "participant_id": "P1",
            "condition_group": "control" if model == "none" else
            "experimental_without_i_plus_1", "session_timestamp_utc": "t",
            "source_text_id": "x", "adapted_text": "A dog.", "target_vocabulary_lemmas": "[]",
            "slm_model_name": model, "generation_latency_ms": 0, "source_text": "A dog.",
        })  # fmt: skip
    fake.replies.append(OPINION)

    assert client.post("/analyze", data={"text": SOURCE}).status_code == 200
    assert fake.calls[0]["model"] == expected
