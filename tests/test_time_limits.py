"""Rehaul Stage 0 Part E: time limits, with a fake clock and no real waiting."""

import pytest

from thesis_tool.adapter import Adapter
from thesis_tool.profiler import get_profiler
from test_adapter import REWRITE, SOURCE, reply


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


from test_attempt_log import FORM, METRICS, app_client  # noqa: F401
from test_step_models import OPINION, LoadingOllama


# --- Part E: time limits, with a fake clock and no real waiting ---


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class SlowOllama(LoadingOllama):
    """Each reply takes a set time on the fake clock; past its limit the call fails
    the way STAT's client fails, with TimeoutError, after waiting the limit."""

    def __init__(self, clock, *timed, load_seconds=5.0):
        super().__init__(*[r for r, _ in timed])
        self.clock, self.seconds = clock, [s for _, s in timed]
        self.load_seconds = load_seconds
        self.timeouts: list[float] = []

    def load(self, model, timeout):
        self.events.append(("load", model))
        if self.load_seconds > timeout:
            self.clock.now += timeout
            raise TimeoutError("load")
        self.clock.now += self.load_seconds
        return {"load_duration": int(self.load_seconds * 1e9)}

    def chat(self, **kwargs):
        seconds = self.seconds.pop(0)
        self.timeouts.append(kwargs["timeout"])
        if seconds > kwargs["timeout"]:
            self.clock.now += kwargs["timeout"]
            self.replies.pop(0)
            self.calls.append(kwargs)
            raise TimeoutError("read timed out")
        self.clock.now += seconds
        return super().chat(**kwargs)


def timed_adapt(profiler, clock, *timed, **options):
    client = SlowOllama(clock, *timed, load_seconds=options.pop("load_seconds", 5.0))
    adapter = Adapter(profiler, client, clock=clock)
    result = adapter.adapt(SOURCE, "B1", False, options.pop("keywords", []),
                           "experimental_without_i_plus_1", model="qwen3.5:9b")  # fmt: skip
    return result, client


def test_the_call_limit_follows_the_formula_with_a_30_second_floor():
    from thesis_tool.adapter import (
        MIN_CALL_LIMIT_S, SLOWEST_PROMPT_S, SLOWEST_TOKENS_PER_S, call_limit,
    )  # fmt: skip

    assert MIN_CALL_LIMIT_S == 30
    assert call_limit(1000) == pytest.approx(
        max(30, 2 * (SLOWEST_PROMPT_S + 1000 / SLOWEST_TOKENS_PER_S))
    )
    assert call_limit(1) == 30
    assert call_limit(2000) > call_limit(1000)  # grows with the reply's length


def test_the_text_limit_sums_the_call_limits_of_every_block_and_attempt():
    from thesis_tool.adapter import MAX_ATTEMPTS, call_limit, num_predict, text_limit

    blocks = ["word " * 300, "word " * 120]
    assert text_limit(blocks) == pytest.approx(
        sum((MAX_ATTEMPTS + 1) * call_limit(num_predict(len(b.split()))) for b in blocks)
    )


def test_every_call_gets_its_own_limit(profiler):
    from thesis_tool.adapter import call_limit, num_predict, word_count

    result, client = timed_adapt(profiler, Clock(), (reply(REWRITE), 8), (reply(REWRITE), 8))

    assert client.timeouts[0] == pytest.approx(call_limit(num_predict(word_count(SOURCE))))
    assert result.unfinished is False


def test_a_call_at_its_limit_uses_up_its_attempt_and_is_not_repeated(profiler):
    result, client = timed_adapt(
        profiler, Clock(), (reply(REWRITE), 999), (reply(REWRITE), 8)
    )

    assert len(client.calls) == 2  # the second call is attempt 2, not a repeat
    assert result.attempt_log[0]["timed_out"] is True
    assert result.adapted_text == REWRITE and result.unfinished is False


def test_a_last_attempt_cut_by_its_limit_delivers_the_best_so_far_as_unfinished(profiler):
    leaked = REWRITE.replace("truly awful", "in your own words")

    result, _ = timed_adapt(profiler, Clock(), (reply(leaked), 8), (reply(REWRITE), 999))

    assert result.adapted_text == leaked
    assert result.unfinished is True
    assert any("unfinished" in w.casefold() for w in result.warnings)


def test_both_steps_load_their_model_before_the_first_call(profiler):
    client = LoadingOllama(OPINION, reply(REWRITE), reply(REWRITE))
    adapter = Adapter(profiler, client)

    adapter.analyze(SOURCE, model="qwen3.5:4b")
    adapter.adapt(SOURCE, "B1", False, [], "experimental_without_i_plus_1",
                  model="qwen3.5:9b")  # fmt: skip

    assert client.events == [
        ("load", "qwen3.5:4b"), ("chat", "qwen3.5:4b"), ("unload", "qwen3.5:4b"),
        ("load", "qwen3.5:9b"), ("chat", "qwen3.5:9b"), ("chat", "qwen3.5:9b"),
    ]


def test_loading_has_its_own_limit_and_never_counts_against_a_call(profiler):
    from thesis_tool.adapter import LOAD_LIMIT_S

    result, client = timed_adapt(
        profiler, Clock(), (reply(REWRITE), 8), (reply(REWRITE), 8), load_seconds=110
    )

    assert LOAD_LIMIT_S == 120
    assert client.events[0] == ("load", "qwen3.5:9b")
    assert result.unfinished is False and result.time_limit_s is not None


def test_a_load_past_its_limit_is_a_clear_error(profiler):
    from thesis_tool.adapter import OllamaUnavailable

    with pytest.raises(OllamaUnavailable, match="load"):
        timed_adapt(profiler, Clock(), (reply(REWRITE), 8), load_seconds=500)


def test_no_attempt_before_the_limit_is_a_clear_error(profiler):
    from thesis_tool.adapter import TimeLimitReached

    with pytest.raises(TimeLimitReached):
        timed_adapt(profiler, Clock(), (reply(REWRITE), 999), (reply(REWRITE), 999),
                    (reply(REWRITE), 999))  # fmt: skip


def test_the_text_limit_stops_further_calls_and_delivers_the_best_so_far(profiler, monkeypatch):
    from thesis_tool import adapter as adapter_module

    leaked = REWRITE.replace("truly awful", "in your own words")
    # A text limit that the first call nearly uses up.
    monkeypatch.setattr(adapter_module, "text_limit", lambda blocks: 10.0)

    result, client = timed_adapt(profiler, Clock(), (reply(leaked), 9), (reply(REWRITE), 8))

    assert len(client.calls) == 2 and client.timeouts[1] == pytest.approx(1.0)
    assert result.adapted_text == leaked and result.unfinished is True


def test_a_text_limit_with_no_attempt_logs_nothing(app_client, monkeypatch):
    from thesis_tool import adapter as adapter_module
    from thesis_tool.storage import StudyStore

    client, fake, path = app_client
    monkeypatch.setattr(adapter_module, "text_limit", lambda blocks: 0.0)
    fake.replies += [reply(REWRITE)] * 3

    response = client.post("/adapt", data=FORM)

    assert response.status_code == 504
    assert "time limit" in response.text
    assert StudyStore(path).events() == []


def test_a_timed_out_request_closes_and_raises_timeout_error():
    import httpx

    from thesis_tool.adapter import OllamaChat

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    chat = OllamaChat("http://127.0.0.1:11434", 600, transport=httpx.MockTransport(handler))

    with pytest.raises(TimeoutError):
        chat.chat(model="m", messages=[], timeout=5)


def test_stat_s_ollama_client_sends_the_ollama_request_and_returns_timings():
    import json

    import httpx

    from thesis_tool.adapter import OllamaChat

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, json={"message": {"content": "{}"}, **METRICS})

    chat = OllamaChat("http://127.0.0.1:11434", 600, transport=httpx.MockTransport(handler))
    response = chat.chat(model="m", messages=[{"role": "user", "content": "x"}],
                         format={"type": "object"}, options={"seed": 42},
                         think=False, keep_alive="15m", timeout=42)  # fmt: skip

    assert seen["body"] == {
        "model": "m", "messages": [{"role": "user", "content": "x"}], "stream": False,
        "think": False, "format": {"type": "object"}, "options": {"seed": 42},
        "keep_alive": "15m",
    }
    assert seen["timeout"]["read"] == 42
    assert response["message"]["content"] == "{}" and response["eval_count"] == 350


def test_a_library_client_read_timeout_uses_up_its_attempt(profiler):
    import httpx

    from test_attempt_log import TimedOllama

    client = TimedOllama(httpx.ReadTimeout("slow"), reply(REWRITE), reply(REWRITE))
    result = Adapter(profiler, client).adapt(
        SOURCE, "B1", False, [], "experimental_without_i_plus_1"
    )

    assert result.attempt_log[0]["timed_out"] is True
    assert result.adapted_text == REWRITE


def test_a_connect_timeout_means_no_server_not_a_slow_reply():
    import httpx

    from thesis_tool.adapter import OllamaChat

    def handler(request):
        raise httpx.ConnectTimeout("no route", request=request)

    chat = OllamaChat("http://127.0.0.1:11434", 600, transport=httpx.MockTransport(handler))

    with pytest.raises(ConnectionError):
        chat.chat(model="m", messages=[], timeout=5)
