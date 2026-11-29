import csv
import io
import json
import re
import sqlite3
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fakes import FakeOllama
from thesis_tool.adapter import EXCERPT_WORDS, MAX_BLOCK_WORDS
from thesis_tool.app import DEFAULT_DB_PATH, OLLAMA_TIMEOUT_S, create_app
from thesis_tool.profiler import get_profiler

SOURCE = (
    "The meticulous researchers decided to abandon the plausible plan because "
    "their dog was sick and the weather was very bad."
)
OPINION = {
    "discipline": "Applied Linguistics",
    "why_this_level": "Long sentence with advanced words.",
    "suitable_for": "Upper-intermediate readers.",
    "suggested_keywords": ["plausible"],
}
REWRITE = {
    "adapted_text": "The meticulous researchers chose to abandon the plausible plan, "
    "because the weather was truly awful and their dog was sick."
}
FORM = {
    "source_text": SOURCE,
    "target_level": "B1",
    "protected_keywords": "plausible, dog",
    "participant_id": "P001",
    "condition_group": "i_plus_1_targeted",
}
MANDATORY = {
    "participant_id", "condition_group", "session_timestamp_utc", "source_text_id",
    "adapted_text", "target_vocabulary_lemmas", "reading_duration_ms",
    "interaction_count", "slm_model_name", "generation_latency_ms",
}


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "data" / "study_records.db"


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def client(fake, db_path):
    app = create_app(profiler=get_profiler(), client=fake, db_path=db_path)
    with TestClient(app) as test_client:
        yield test_client


def export(client) -> list[dict]:
    response = client.get("/admin/export.csv")
    assert response.status_code == 200
    return list(csv.DictReader(io.StringIO(response.content.decode("utf-8"))))


def adapt(client, fake, **overrides):
    fake.replies.append(REWRITE)
    return client.post("/adapt", data=FORM | overrides)


def event_id(response) -> int:
    return int(re.search(r'data-event-id="(\d+)"', response.text).group(1))


def test_default_database_location():
    assert DEFAULT_DB_PATH.parts[-2:] == ("data", "study_records.db")


def test_timeout_covers_the_largest_single_reply_on_a_cpu():
    # The limit applies per call: a 2.2 tokens/word reply budget, at the 3 tokens/s
    # measured on a CPU-only 16 GB PC.
    assert OLLAMA_TIMEOUT_S == 600.0
    assert OLLAMA_TIMEOUT_S >= max(MAX_BLOCK_WORDS, EXCERPT_WORDS) * 2.2 / 3


def test_index_offers_the_paste_form(client):
    response = client.get("/")

    assert response.status_code == 200
    assert 'action="/analyze"' in response.text
    assert 'name="text"' in response.text


# --- step 1 ---


def test_analyze_shows_diagnosis_and_configuration_form(client, fake):
    fake.replies.append(OPINION)

    response = client.post("/analyze", data={"text": SOURCE})

    page = response.text
    assert response.status_code == 200
    level = get_profiler().diagnose(SOURCE).overall_level
    assert f'data-level="{level}"' in page
    for expected in OPINION["discipline"], OPINION["why_this_level"], OPINION["suitable_for"]:
        assert expected in page
    assert 'data-keyword="plausible"' in page
    assert 'action="/adapt"' in page
    for name in ("source_text", "target_level", "i_plus_1", "protected_keywords",
                 "participant_id", "condition_group", "model"):
        assert f'name="{name}"' in page
    for option in ("A1", "A1+", "B2+", "C2", "control", "untargeted_adaptation",
                   "i_plus_1_targeted"):
        assert f'value="{option}"' in page


def test_analyze_without_ollama_still_shows_offline_level(client, fake):
    fake.replies.append(ConnectionError("refused"))

    response = client.post("/analyze", data={"text": SOURCE})

    assert response.status_code == 200
    assert "data-level=" in response.text
    assert "Only the offline diagnosis is shown" in response.text


@pytest.mark.parametrize("data", [{}, {"text": "  "}, {"text": "dog " * 1501}])
def test_analyze_rejects_empty_or_oversized_text(client, data):
    response = client.post("/analyze", data=data)

    assert response.status_code == 422
    assert 'role="alert"' in response.text


def test_analyze_escapes_markup_from_text_and_model(client, fake):
    fake.replies.append(OPINION | {"why_this_level": "<img src=x onerror=a()>"})

    response = client.post(
        "/analyze", data={"text": "A </textarea><script>alert(1)</script> dog."}
    )

    assert "<script>alert(1)" not in response.text
    assert "<img src=x" not in response.text


def test_model_dropdown_defaults_to_the_4b_model(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    select = re.search(r'<select id="model".*?</select>', page, re.S).group()
    assert re.findall(r'value="([^"]+)"', select) == ["qwen3.5:4b", "qwen3.5:9b"]
    assert "(high-capacity GPU)" in select


# --- step 2 ---


def test_adapt_shows_both_texts_and_the_report(client, fake):
    response = adapt(client, fake)

    page = response.text
    assert response.status_code == 200
    assert "very bad" in page and "truly awful" in page
    assert "Target level" in page and "Adapted level" in page
    assert 'href="/admin/export.csv"' in page
    assert event_id(response) == 1


def test_adapt_logs_every_mandatory_field(client, fake):
    adapt(client, fake)

    (row,) = export(client)
    assert MANDATORY <= row.keys()
    assert row["event_type"] == "adaptation"
    assert row["participant_id"] == "P001"
    assert row["condition_group"] == "i_plus_1_targeted"
    assert row["adapted_text"] == REWRITE["adapted_text"]
    assert json.loads(row["target_vocabulary_lemmas"]) == ["plausible", "dog"]
    assert json.loads(row["glossed_keywords"]) == ["plausible"]
    assert json.loads(row["missing_keywords"]) == []
    assert row["slm_model_name"] == "qwen3.5:4b"
    assert int(row["generation_latency_ms"]) >= 0
    assert re.fullmatch(r"[0-9a-f]{16}", row["source_text_id"])
    stamp = datetime.fromisoformat(row["session_timestamp_utc"])
    assert stamp.utcoffset() == timedelta(0)
    assert row["target_level"] == "B1"
    assert row["i_plus_1"] == "0"
    assert row["within_parity"] == "1"
    assert row["original_word_count"] == "20"
    assert row["reading_duration_ms"] == ""


def test_selected_model_is_used_and_logged(client, fake, db_path):
    adapt(client, fake, model="qwen3.5:9b")

    assert fake.calls[0]["model"] == "qwen3.5:9b"
    (row,) = export(client)
    assert row["slm_model_name"] == "qwen3.5:9b"
    connection = sqlite3.connect(db_path)
    try:
        stored = connection.execute("SELECT slm_model_name FROM events").fetchall()
    finally:
        connection.close()
    assert stored == [("qwen3.5:9b",)]


def test_checked_i_plus_1_and_blank_level_are_applied(client, fake):
    adapt(client, fake, target_level="", i_plus_1="on")

    (row,) = export(client)
    assert row["i_plus_1"] == "1"
    assert row["selected_level"] == ""
    assert row["target_level"] != row["source_level"] or row["source_level"] == "C2"


def test_same_source_gets_same_id_and_rows_are_appended(client, fake):
    adapt(client, fake)
    adapt(client, fake, participant_id="P002", source_text=SOURCE + "\r\n")

    rows = export(client)
    assert [r["id"] for r in rows] == ["1", "2"]
    assert rows[0]["source_text_id"] == rows[1]["source_text_id"]


def test_control_condition_logs_unchanged_text_without_model(client, fake):
    response = client.post("/adapt", data=FORM | {"condition_group": "control"})

    assert response.status_code == 200
    assert fake.calls == []
    (row,) = export(client)
    assert row["adapted_text"] == SOURCE
    assert row["slm_model_name"] == "none"


def test_untargeted_condition_logs_no_targeting(client, fake):
    adapt(client, fake, condition_group="untargeted_adaptation", i_plus_1="on")

    (row,) = export(client)
    assert row["i_plus_1"] == "0"
    assert row["target_level"] == "B1"
    assert json.loads(row["target_vocabulary_lemmas"]) == []
    assert json.loads(row["glossed_keywords"]) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_text": ""},
        {"target_level": "D1"},
        {"condition_group": "placebo"},
        {"condition_group": ""},
        {"participant_id": ""},
        {"participant_id": "=HYPERLINK(1)"},
        {"participant_id": "jane@example.org"},
        {"participant_id": "P" * 65},
        {"model": "llama3"},
        {"model": "qwen3.5:2b"},
    ],
)
def test_invalid_input_is_rejected_and_not_logged(client, fake, overrides):
    response = client.post("/adapt", data=FORM | overrides)

    assert response.status_code == 422
    assert 'role="alert"' in response.text
    assert fake.calls == []
    assert export(client) == []


@pytest.mark.parametrize(
    ("replies", "status"),
    [([ConnectionError("refused")], 503), (["nope", "nope"], 502)],
)
def test_model_failure_is_readable_and_not_logged(client, fake, replies, status):
    fake.replies.extend(replies)

    response = client.post("/adapt", data=FORM)

    assert response.status_code == status
    assert 'role="alert"' in response.text
    assert "Traceback" not in response.text
    assert export(client) == []


# --- reading behaviour ---


def test_reading_event_appends_a_row_linked_to_the_adaptation(client, fake):
    first = event_id(adapt(client, fake))
    before = export(client)

    response = client.post(
        "/reading",
        data={"event_id": first, "reading_duration_ms": 5200, "interaction_count": 3},
    )

    assert response.status_code == 200
    original, reading = export(client)
    assert original == before[0]
    assert reading["event_type"] == "reading"
    assert reading["ref_event_id"] == str(first)
    assert reading["reading_duration_ms"] == "5200"
    assert reading["interaction_count"] == "3"
    for field in MANDATORY - {
        "reading_duration_ms", "interaction_count", "session_timestamp_utc",
    }:
        assert reading[field] == original[field]


@pytest.mark.parametrize(
    ("data", "status"),
    [
        ({"event_id": 99}, 404),
        ({"reading_duration_ms": -1}, 422),
        ({"interaction_count": -1}, 422),
    ],
)
def test_bad_reading_event_is_rejected(client, fake, data, status):
    adapt(client, fake)
    form = {"event_id": 1, "reading_duration_ms": 10, "interaction_count": 0}

    response = client.post("/reading", data=form | data)

    assert response.status_code == status
    assert len(export(client)) == 1


def test_reading_cannot_reference_another_reading(client, fake):
    adapt(client, fake)
    form = {"event_id": 1, "reading_duration_ms": 10, "interaction_count": 0}
    client.post("/reading", data=form)

    assert client.post("/reading", data=form | {"event_id": 2}).status_code == 404


# --- storage ---


def test_database_uses_wal_and_refuses_changes_to_rows(client, fake, db_path):
    adapt(client, fake)

    connection = sqlite3.connect(db_path)
    try:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for statement in ("UPDATE events SET participant_id = 'x'", "DELETE FROM events"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                connection.execute(statement)
    finally:
        connection.close()


def test_records_survive_an_app_restart(client, fake, db_path):
    adapt(client, fake)

    app = create_app(profiler=get_profiler(), client=FakeOllama(), db_path=db_path)
    with TestClient(app) as restarted:
        assert len(export(restarted)) == 1


def test_export_is_utf8_csv_with_header_when_empty(client):
    response = client.get("/admin/export.csv")

    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert "attachment" in response.headers["content-disposition"]
    assert MANDATORY <= set(response.text.splitlines()[0].split(","))


def test_export_keeps_unicode_and_neutralises_formulas(client, fake):
    text = "=SUM(A1) is a café formula, the dog said “naïve”.\nSecond line."

    client.post("/adapt", data=FORM | {"source_text": text, "condition_group": "control"})

    (row,) = export(client)
    assert row["adapted_text"] == "'" + text
