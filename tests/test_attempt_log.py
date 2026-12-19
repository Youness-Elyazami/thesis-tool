"""Rehaul Stage 0 Part C: per-call timings and the attempt log."""

import pytest

from fakes import FakeOllama
from thesis_tool.adapter import Adapter
from thesis_tool.profiler import get_profiler
from test_adapter import REWRITE, SOURCE, reply


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


# --- Part C: what every model call and every attempt leaves in the log ---

METRICS = {
    "total_duration": 9_000_000_000, "load_duration": 1_000_000_000,
    "prompt_eval_duration": 500_000_000, "eval_duration": 7_000_000_000,
    "prompt_eval_count": 900, "eval_count": 350, "done_reason": "stop",
}  # fmt: skip


class TimedOllama(FakeOllama):
    """A fake Ollama that reports timings, done_reason and the /api/ps sizes."""

    def __init__(self, *replies, metrics=None, vram=(5_000_000_000, 5_000_000_000)):
        super().__init__(*replies)
        self.metrics = metrics or [METRICS]
        self.vram = vram

    def chat(self, **kwargs):
        response = super().chat(**kwargs)
        extra = self.metrics[min(len(self.calls), len(self.metrics)) - 1]
        return response | extra

    def ps(self):
        size_vram, size = self.vram
        return {"models": [{"name": self.calls[-1]["model"], "size": size,
                            "size_vram": size_vram}]}  # fmt: skip


def adapt_with(profiler, client, **options):
    return Adapter(profiler, client).adapt(
        options.pop("text", SOURCE), "B1", False, options.pop("keywords", []),
        "experimental_without_i_plus_1", **options,
    )  # fmt: skip


def test_every_call_keeps_its_timings_counts_and_gpu_share(profiler):
    client = TimedOllama(reply(REWRITE), reply(REWRITE), vram=(3_000_000_000, 6_000_000_000))

    result = adapt_with(profiler, client)

    call = result.attempt_log[0]["calls"][0]
    assert {k: call[k] for k in METRICS} == METRICS
    assert call["num_ctx"] == client.calls[0]["options"]["num_ctx"]
    assert call["num_predict"] == client.calls[0]["options"]["num_predict"]
    assert call["gpu_share"] == 0.5 and call["size_bytes"] == 6_000_000_000
    assert call["ran_on"] is False and call["json_end"] == "clean"


def test_a_server_without_timings_leaves_them_blank(profiler):
    result = adapt_with(profiler, FakeOllama(reply(REWRITE), reply(REWRITE)))

    call = result.attempt_log[0]["calls"][0]
    assert call["load_duration"] is None and call["done_reason"] is None
    assert call["gpu_share"] is None and call["size_bytes"] is None
    assert call["ran_on"] is False


@pytest.mark.parametrize(
    ("tail", "end"), [("", "clean"), ("\n  \n", "trailing whitespace"),
                      (' {"adapted', "trailing junk")],
)  # fmt: skip
def test_complete_json_cut_at_the_token_limit_is_used_and_logged_as_ran_on(profiler, tail, end):
    import json

    content = json.dumps(reply(REWRITE)) + tail
    client = TimedOllama(content, content, metrics=[METRICS | {"done_reason": "length"}])

    result = adapt_with(profiler, client)

    assert result.adapted_text == REWRITE
    call = result.attempt_log[0]["calls"][0]
    assert call["ran_on"] is True and call["json_end"] == end
    assert result.attempt_log[0]["block"] == 1 and result.attempt_log[0]["attempt"] == 1


def test_every_attempt_keeps_its_text_checks_ranking_and_whether_it_won(profiler):
    leaked = REWRITE.replace("truly awful", "in your own words")

    result = adapt_with(profiler, TimedOllama(reply(leaked), reply(REWRITE)))

    first, second = result.attempt_log
    assert first["text"] == leaked and second["text"] == REWRITE
    assert "leak" in first["failed_checks"]
    assert first["ranking"]["no_leak"] is False and second["ranking"]["no_leak"] is True
    assert [first["won"], second["won"]] == [False, True]
    assert first["calls"][0]["eval_count"] == 350


def test_the_ranking_entries_are_the_score_the_attempts_are_ranked_by():
    from thesis_tool.adapter import BlockRewrite

    rewrite = BlockRewrite("x", 1, ["a"], {"copy": "", "long": ""}, 3, 0.7, {"b": "B2"})

    assert tuple(rewrite.ranking.values()) == rewrite.score
    assert len(set(rewrite.ranking)) == len(rewrite.score)


def test_an_invalid_reply_keeps_what_the_model_sent(profiler):
    result = adapt_with(profiler, TimedOllama("not json", reply(REWRITE)))

    first = result.attempt_log[0]
    assert first["invalid_reply"] is True and first["reply"] == "not json"
    assert first["calls"][0]["eval_count"] == 350


# --- Part C: the attempt log reaches the raw CSV and the stress results only ---


@pytest.fixture
def app_client(tmp_path, profiler):
    from fastapi.testclient import TestClient

    from thesis_tool.app import create_app

    fake = TimedOllama()
    app = create_app(profiler=profiler, client=fake, db_path=tmp_path / "study.db")
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        yield client, fake, tmp_path / "study.db"


FORM = {
    "source_text": SOURCE, "target_level": "B1", "protected_keywords": "dog",
    "participant_id": "P001", "condition_group": "experimental_without_i_plus_1",
}  # fmt: skip


def test_the_attempt_log_is_stored_and_in_the_raw_csv_only(app_client):
    import csv
    import io
    import json

    from openpyxl import load_workbook

    client, fake, _ = app_client
    fake.replies += [reply(REWRITE)] * 2
    assert client.post("/adapt", data=FORM).status_code == 200

    raw = list(csv.DictReader(io.StringIO(client.get("/admin/export.csv").text)))
    stored = json.loads(raw[0]["attempt_records"])
    assert stored["attempts"][0]["text"] == REWRITE
    assert stored["attempts"][0]["calls"][0]["done_reason"] == "stop"
    book = load_workbook(io.BytesIO(client.get("/admin/export.xlsx").content)).active
    header = [cell.value for cell in book[1]]
    assert not any("attempt" in str(h).casefold() and "record" in str(h).casefold()
                   for h in header)  # fmt: skip
    pspp = client.get("/admin/export_pspp.csv")
    assert pspp.status_code == 200
    assert "attempt" not in pspp.text.splitlines()[0] and REWRITE not in pspp.text


def test_an_old_log_without_the_column_still_opens_and_exports(tmp_path):
    import sqlite3

    from thesis_tool.storage import COLUMNS, StudyStore

    path = tmp_path / "old.db"
    old = {k: v for k, v in COLUMNS.items() if k != "attempt_records"}
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                   + ", ".join(f"{k} {v}" for k, v in old.items()) + ")")  # fmt: skip
        db.execute(
            "INSERT INTO events (event_type, participant_id, condition_group, "
            "session_timestamp_utc, source_text_id, adapted_text, "
            "target_vocabulary_lemmas, slm_model_name, generation_latency_ms, source_text) "
            "VALUES ('adaptation', 'P1', 'control', 't', 'x', 'A dog.', '[]', 'none', 0, "
            "'A dog.')"
        )

    store = StudyStore(path)

    assert "attempt_records" in COLUMNS
    assert store.events()[0]["attempt_records"] is None
    assert "attempt_records" in store.export_csv().splitlines()[0]


def test_the_stress_results_hold_the_attempt_records(profiler):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_benchmark

    adapter = Adapter(profiler, TimedOllama(reply(REWRITE), reply(REWRITE)))
    entry = {"id": "T1", "discipline": "", "source_text": SOURCE, "target_keywords": []}
    settings = {"target_level": "B1", "condition": "experimental_without_i_plus_1",
                "model": "qwen3.5:9b"}  # fmt: skip

    result = run_benchmark.run_passage(profiler, adapter, entry, settings)

    stored = json.loads(result["summary_row"]["attempt_records"])
    assert stored["attempts"][0]["text"] == REWRITE
    assert result["keyword_verification"]["attempt_log"][0]["calls"][0]["eval_count"] == 350
