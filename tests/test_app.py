import csv
import hashlib
import html
import io
import json
import re
import sqlite3
import time
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fakes import FakeOllama
from thesis_tool import ollama_models
from thesis_tool.adapter import EXCERPT_WORDS, MAX_BLOCK_WORDS, OllamaChat, OpenAIChat
from thesis_tool.app import (
    DEFAULT_DB_PATH,
    OLLAMA_TIMEOUT_S,
    WINDOW_QUIPS,
    create_app,
)
from thesis_tool.profiler import MEASUREMENT_VERSION, LexicalProfiler, get_profiler
from thesis_tool.storage import COLUMNS, StudyStore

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
# Easier than SOURCE and within B1 apart from the keyword; it holds a 2-word gloss
# that no one asked for, which is simply left in the model's text.
REWRITE = {
    "adapted_text": "The careful researchers chose to abandon the plausible, or "
    "likely, plan, because the weather was truly awful and their dog was sick."
}
FORM = {
    "source_text": SOURCE,
    "target_level": "B1",
    "protected_keywords": "plausible, dog",
    "participant_id": "P001",
    "condition_group": "experimental_i_plus_1",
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
    with TestClient(app, client=("127.0.0.1", 50000)) as test_client:
        yield test_client


@pytest.fixture
def remote(client):
    """Another device on the network, reaching the same app."""
    return TestClient(client.app, client=("192.168.1.20", 50000))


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
    # The limit applies per call: a 2.5 tokens/word reply budget, at the 3 tokens/s
    # measured on a CPU-only 16 GB PC.
    assert OLLAMA_TIMEOUT_S == 600.0
    assert OLLAMA_TIMEOUT_S >= max(MAX_BLOCK_WORDS, EXCERPT_WORDS) * 2.5 / 3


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
    for name in ("source_text", "target_level", "protected_keywords",
                 "participant_id", "condition_group", "model", "item_treatments"):
        assert f'name="{name}"' in page
    assert 'name="i_plus_1"' not in page  # the condition decides i+1, not the form
    for option in ("A1", "A1+", "B2+", "C2", "control", "experimental_without_i_plus_1",
                   "experimental_i_plus_1"):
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
    assert re.findall(r'value="([^"]+)"', select) == ["qwen3.5:4b", "qwen3.5:9b", "qwen2.5:3b"]
    assert "(high-capacity GPU)" in select and "(fast CPU)" in select


# --- step 2 ---


def test_adapt_shows_both_texts_and_the_report(client, fake):
    response = adapt(client, fake)

    page = response.text
    assert response.status_code == 200
    assert "very bad" in page and "truly awful" in page
    assert "Effective target" in page and "Adapted level" in page
    assert 'href="/admin/export.csv"' in page
    assert event_id(response) == 1


def test_adapt_logs_every_mandatory_field(client, fake):
    adapt(client, fake)

    (row,) = export(client)
    assert MANDATORY <= row.keys()
    assert row["event_type"] == "adaptation"
    assert row["participant_id"] == "P001"
    assert row["condition_group"] == "experimental_i_plus_1"
    assert row["adapted_text"] == REWRITE["adapted_text"]
    assert json.loads(row["target_vocabulary_lemmas"]) == ["plausible", "dog"]
    assert json.loads(row["glossed_keywords"]) == []  # zero-gloss default
    assert json.loads(row["comma_glossed_items"]) == []
    assert json.loads(row["missing_keywords"]) == []
    assert row["slm_model_name"] == "qwen3.5:4b"
    assert int(row["generation_latency_ms"]) >= 0
    assert re.fullmatch(r"[0-9a-f]{16}", row["source_text_id"])
    stamp = datetime.fromisoformat(row["session_timestamp_utc"])
    assert stamp.utcoffset() == timedelta(0)
    assert row["target_level"] == "B1+"  # Experimental i+1 aims a half-step up
    assert row["i_plus_1"] == "1"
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


@pytest.mark.parametrize(
    "form", [{"model": "mistral:7b"}, {"model": "", "custom_model": "mistral:7b"}]
)
def test_a_custom_model_is_used_and_logged_exactly(client, fake, db_path, form):
    adapt(client, fake, **form)

    assert fake.calls[0]["model"] == "mistral:7b"
    (row,) = export(client)
    assert row["slm_model_name"] == "mistral:7b"
    connection = sqlite3.connect(db_path)
    try:
        stored = connection.execute("SELECT slm_model_name FROM events").fetchall()
    finally:
        connection.close()
    assert stored == [("mistral:7b",)]


def test_a_preset_wins_over_a_stale_custom_field(client, fake):
    adapt(client, fake, model="qwen3.5:9b", custom_model="mistral:7b")

    assert fake.calls[0]["model"] == "qwen3.5:9b"


def test_the_custom_model_card_has_a_name_field(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    assert 'name="custom_model"' in page and "Custom model" in page
    assert re.search(r'<option value="">Custom model</option>', page)


def test_checked_i_plus_1_and_blank_level_are_applied(client, fake):
    fake.replies.append(REWRITE)  # B1+ undershoots a B2+ target, so STAT retries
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
    assert json.loads(row["target_vocabulary_lemmas"]) == ["plausible", "dog"]


def test_experimental_without_i_plus_1_ignores_a_posted_i_plus_1(client, fake):
    adapt(client, fake, condition_group="experimental_without_i_plus_1", i_plus_1="on")

    (row,) = export(client)
    assert row["i_plus_1"] == "0"
    assert row["target_level"] == "B1"
    assert json.loads(row["target_vocabulary_lemmas"]) == ["plausible", "dog"]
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
        {"model": "", "custom_model": "two words"},
        {"model": "llama 3"},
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
    with TestClient(app, client=("127.0.0.1", 50000)) as restarted:
        assert len(export(restarted)) == 1


def test_export_is_utf8_csv_with_header_when_empty(client):
    response = client.get("/admin/export.csv")

    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert "attachment" in response.headers["content-disposition"]
    assert MANDATORY <= set(response.text.splitlines()[0].split(","))


def test_export_keeps_unicode_and_neutralises_formulas(client, fake):
    # A blank line: single newlines are joined as hard wraps.
    text = "=SUM(A1) is a café formula, the dog said “naïve”.\n\nSecond line."

    client.post("/adapt", data=FORM | {"source_text": text, "condition_group": "control"})

    (row,) = export(client)
    assert row["adapted_text"] == "'" + text


# --- external validation sub-metrics ---

SUB_METRICS = [
    "source_lexical_score", "adapted_lexical_score", "source_syntactic_score",
    "adapted_syntactic_score", "source_words_per_sentence",
    "adapted_words_per_sentence", "source_subordinate_clauses",
    "adapted_subordinate_clauses", "adapted_connective_density", "ngsl_coverage_pct",
    "nawl_coverage_pct",
]


def test_export_has_every_validation_sub_metric(client, fake):
    adapt(client, fake)

    (row,) = export(client)
    profiler = get_profiler()
    before, after = profiler.diagnose(SOURCE), profiler.diagnose(row["adapted_text"])
    assert set(SUB_METRICS) <= row.keys()
    assert float(row["source_lexical_score"]) == before.lexical_score
    assert float(row["adapted_lexical_score"]) == after.lexical_score
    assert float(row["source_syntactic_score"]) == before.syntactic_score
    assert float(row["adapted_syntactic_score"]) == after.syntactic_score
    assert float(row["source_words_per_sentence"]) == 20.0
    assert float(row["adapted_words_per_sentence"]) == 22.0
    assert float(row["source_subordinate_clauses"]) == (
        before.syntactic.clauses_per_sentence
    )
    assert float(row["adapted_subordinate_clauses"]) == (
        after.syntactic.clauses_per_sentence
    )
    assert float(row["adapted_connective_density"]) == (
        after.syntactic.connective_density
    )


def test_control_rows_measure_the_unchanged_text_twice(client, fake):
    client.post("/adapt", data=FORM | {"condition_group": "control"})

    (row,) = export(client)
    for name in ("lexical_score", "words_per_sentence", "subordinate_clauses"):
        assert row[f"source_{name}"] == row[f"adapted_{name}"] != ""


def test_reading_rows_repeat_the_sub_metrics(client, fake):
    first = event_id(adapt(client, fake))
    client.post(
        "/reading",
        data={"event_id": first, "reading_duration_ms": 5, "interaction_count": 0},
    )

    original, reading = export(client)
    assert [reading[name] for name in SUB_METRICS] == [
        original[name] for name in SUB_METRICS
    ]


def test_export_reports_word_list_coverage_of_the_adapted_text(tmp_path, db_path):
    (tmp_path / "ngsl.csv").write_text("the\ndog\n", encoding="utf-8")
    (tmp_path / "nawl.csv").write_text("hypothesis\n", encoding="utf-8")
    app = create_app(
        profiler=LexicalProfiler(wordlist_dir=tmp_path),
        client=FakeOllama(),
        db_path=db_path,
    )
    text = "The dog tests the hypothesis."

    with TestClient(app, client=("127.0.0.1", 50000)) as local:
        local.post(
            "/adapt",
            data=FORM | {"source_text": text, "condition_group": "control"},
        )
        (row,) = export(local)

    assert float(row["ngsl_coverage_pct"]) == 60.0
    assert float(row["nawl_coverage_pct"]) == 20.0


def test_a_database_from_an_earlier_version_gains_the_new_columns(tmp_path):
    path = tmp_path / "study_records.db"
    old = {name: kind for name, kind in COLUMNS.items() if name not in SUB_METRICS}
    connection = sqlite3.connect(path)
    columns = ", ".join(f"{name} {kind}" for name, kind in old.items())
    required = {
        name: 1 if "INTEGER" in kind else "x"
        for name, kind in old.items()
        if "NOT NULL" in kind
    }
    with connection:
        connection.execute(
            f"CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, {columns})"
        )
        connection.execute(
            f"INSERT INTO events ({', '.join(required)}) "
            f"VALUES ({', '.join('?' * len(required))})",
            list(required.values()),
        )
    connection.close()

    store = StudyStore(path)
    store.append(required | {"adapted_lexical_score": 2.5})
    StudyStore(path)  # reopening changes nothing

    first, second = csv.DictReader(io.StringIO(store.export_csv()))
    assert first["participant_id"] == "x" and first["adapted_lexical_score"] == ""
    assert second["adapted_lexical_score"] == "2.5"
    assert set(SUB_METRICS) <= first.keys()


# --- STAT interface ---


def test_pages_carry_the_stat_name_and_toolbar(client):
    page = client.get("/").text

    assert "STAT — Smart Text Adaptation Tool" in page
    assert ">New text</a>" in page and ">History</button>" in page
    assert 'href="/admin/export.csv"' in page
    assert client.get("/static/stat-icon.svg").status_code == 200


def test_analysis_explains_the_level_without_the_model(client, fake):
    fake.replies.append(ConnectionError("refused"))

    page = client.post("/analyze", data={"text": SOURCE}).text

    assert get_profiler().diagnose(SOURCE).reasoning in page
    assert "Why this level" in page


def test_analysis_table_lists_words_per_band_and_marks_advanced_ones(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    row = re.search(r'<tr class="advanced">\s*<th[^>]*>.*?C2.*?</tr>', page, re.S)
    assert row and "meticulous" in row.group()
    assert '<span class="word">dog</span>' in page


def test_result_shows_changes_comparison_and_copy_button(client, fake):
    page = adapt(client, fake).text

    for expected in (
        "What changed", "Syntax: average sentence length", "Words per sentence",
        "Subordinate clauses per sentence", "Composite score (of 6)", "C2 words",
        "Copy text",
    ):
        assert expected in page


def test_toolbar_is_hidden_in_the_reading_view(client, fake):
    page = adapt(client, fake).text

    assert re.search(r'<header class="[^"]*\bresearcher\b', page)
    assert re.search(r'<dialog id="history" class="[^"]*\bresearcher\b', page)


def test_result_offers_a_read_only_view_that_shows_no_timer(client, fake):
    page = adapt(client, fake).text

    for expected in (
        "<h2>Step 3: Reading view</h2>", "Read adapted text only</button>",
        "Hides diagnostics and metrics so only the adapted passage is shown on screen.",
        '<span class="label">Back to results</span></button>',
    ):
        assert expected in page
    for removed in (
        "Timed reading", "timed reading", "Finish reading", "Reading saved",
    ):
        assert removed not in page


def test_reading_view_script_submits_time_and_clicks(client, fake):
    page = adapt(client, fake).text

    # The browser behaviour itself is outside pytest; this guards the wiring.
    for sent in (
        'fetch("/reading"', "reading_duration_ms: duration",
        "interaction_count: clicks",
    ):
        assert sent in page


# --- non-target words above target ---


def verification(page: str) -> str:
    """Visible text of the word-ceiling row in the Verification table."""
    row = re.search(
        r'<th scope="row">Non-target words above target</th>(.*?)</tr>', page, re.S
    )
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", row.group(1))).split())


def test_verification_reports_no_word_above_target(client, fake):
    page = adapt(client, fake).text

    assert verification(page) == "✓ none"
    assert "Non-target words above B1" not in page


def test_verification_and_banner_name_the_remaining_words(client, fake):
    hard = {"adapted_text": REWRITE["adapted_text"].replace("careful", "meticulous")}
    fake.replies += [hard, hard]

    page = client.post("/adapt", data=FORM).text

    assert verification(page) == "meticulous (C2)"
    banner = page[: page.index('id="controls"')]
    assert "Non-target words above B1" in banner and "meticulous (C2)" in banner


def test_control_result_marks_the_word_check_as_not_applied(client, fake):
    page = adapt(client, fake, condition_group="control").text

    assert verification(page) == "not checked (source text unchanged)"


# --- history ---


def test_history_lists_adaptations_newest_first(client, fake):
    adapt(client, fake)
    client.post(
        "/reading",
        data={"event_id": 1, "reading_duration_ms": 10, "interaction_count": 0},
    )
    adapt(client, fake, participant_id="P002")

    records = client.get("/api/history").json()

    assert [r["id"] for r in records] == [3, 1]
    newest = records[0]
    assert newest["participant_id"] == "P002"
    assert newest["condition_group"] == "experimental_i_plus_1"
    assert newest["excerpt"] == SOURCE[:120]
    assert {"session_timestamp_utc", "source_level", "adapted_level",
            "original_word_count", "adapted_word_count"} <= newest.keys()


def test_history_record_reopens_texts_with_the_same_comparison(client, fake):
    page = adapt(client, fake).text

    record = client.get("/api/history/1").json()

    assert record["source_text"] == SOURCE
    assert record["adapted_text"] == REWRITE["adapted_text"]
    assert record["comparison"]["change_summary"] in html.unescape(page)
    assert record["comparison"]["rows"][0]["metric"] == "Measured CEFR level"


@pytest.mark.parametrize("record_id", [2, 99])
def test_history_has_no_record_for_readings_or_unknown_ids(client, fake, record_id):
    adapt(client, fake)
    client.post(
        "/reading",
        data={"event_id": 1, "reading_duration_ms": 10, "interaction_count": 0},
    )

    assert client.get(f"/api/history/{record_id}").status_code == 404
    assert client.get(f"/?record_id={record_id}").status_code == 404


def test_saved_source_text_reopens_in_the_paste_form(client, fake):
    adapt(client, fake)

    page = client.get("/?record_id=1").text

    assert f">{SOURCE}</textarea>" in page
    assert len(fake.calls) == 1


# --- other devices on the network ---


@pytest.mark.parametrize(
    "path", ["/api/history", "/api/history/1", "/?record_id=1", "/admin/export.csv"]
)
def test_study_records_stay_on_the_host_computer(client, fake, remote, path):
    adapt(client, fake)

    assert remote.get(path).status_code == 403


def test_other_devices_can_analyse_but_see_no_record_controls(client, fake, remote):
    fake.replies.append(OPINION)

    response = remote.post("/analyze", data={"text": SOURCE})

    assert response.status_code == 200
    assert ">History</button>" not in response.text
    assert "/admin/export.csv" not in response.text


def test_quit_is_offered_only_when_the_launcher_asks_for_it(client):
    headers = {"X-STAT-Quit": "1"}
    assert ">Quit STAT</button>" not in client.get("/").text
    assert client.post("/quit", headers=headers).status_code == 404

    quits = []
    client.app.state.quit = lambda: quits.append(True)

    assert ">Quit STAT</button>" in client.get("/").text
    assert client.post("/quit").status_code == 403
    assert quits == []
    assert client.post("/quit", headers=headers).status_code == 200
    assert quits == [True]


def test_quit_is_refused_from_other_devices(client, remote):
    client.app.state.quit = lambda: pytest.fail("quit from another device")

    response = remote.post("/quit", headers={"X-STAT-Quit": "1"})

    assert response.status_code == 403


def test_classroom_address_is_shown_on_the_host_only(client, remote):
    client.app.state.lan_url = "http://192.168.1.2:8765"

    assert "http://192.168.1.2:8765" in client.get("/").text
    assert "http://192.168.1.2:8765" not in remote.get("/").text


def test_copy_never_asks_for_clipboard_permission(client):
    # Classroom devices on plain HTTP have no async clipboard; execCommand works
    # there and asks for no permission.
    page = client.get("/").text

    assert "navigator.clipboard" not in page
    assert 'document.execCommand("copy")' in page


# --- optional models ---

PULL = {"X-STAT-Request": "1"}


def model_status(client) -> dict:
    return client.get("/api/models/status").json()


def pull(client, model="qwen3.5:9b"):
    return client.post("/api/models/pull", data={"model": model}, headers=PULL)


def wait_for_download(client, state: str) -> dict:
    deadline = time.monotonic() + 5
    while (download := model_status(client)["download"]) is None or download[
        "state"
    ] != state:
        assert time.monotonic() < deadline, download
        time.sleep(0.01)
    return download


def test_status_lists_installed_and_missing_models(client, ollama_server):
    assert model_status(client) == {
        "installed": ["qwen3.5:4b"],
        "downloadable": True,
        "default": "qwen3.5:4b",
        "url": ollama_server.url,
        "ollama_available": True,
        "models": [
            {"name": "qwen3.5:4b", "installed": True},
            {"name": "qwen3.5:9b", "installed": False},
            {"name": "qwen2.5:3b", "installed": False},
        ],
        "download": None,
    }


def test_status_without_ollama_reports_unknown_models(client, monkeypatch):
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", "http://127.0.0.1:9")

    status = model_status(client)

    assert status["ollama_available"] is False
    assert [m["installed"] for m in status["models"]] == [None, None, None]


def test_pull_downloads_an_optional_model(client, ollama_server):
    assert pull(client).json() == {"started": True}

    download = wait_for_download(client, "done")

    assert download["model"] == "qwen3.5:9b" and download["percent"] == 100
    assert model_status(client)["models"][1]["installed"] is True


def test_installed_model_is_not_downloaded_again(client, ollama_server):
    assert pull(client, "qwen3.5:4b").json() == {"started": False}

    assert ollama_server.pulled == []
    assert model_status(client)["download"] is None


def test_running_download_reports_progress_and_refuses_a_second_model(
    client, ollama_server
):
    ollama_server.installed.clear()
    ollama_server.pull_lines = ollama_server.pull_lines[:2]
    ollama_server.stall = True
    pull(client)
    deadline = time.monotonic() + 5
    while model_status(client)["download"]["percent"] != 25:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert pull(client).status_code == 200
    second = pull(client, "qwen3.5:4b")

    assert second.status_code == 409 and "downloading" in second.json()["detail"]
    assert ollama_server.pulled == ["qwen3.5:9b"]


def test_cancel_aborts_the_ollama_request_and_resets(client, ollama_server):
    ollama_server.pull_lines = ollama_server.pull_lines[:2]
    ollama_server.stall = True
    pull(client)
    wait_for_download(client, "downloading")
    deadline = time.monotonic() + 5
    while not ollama_server.pulled:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    response = client.post("/api/models/cancel", headers=PULL)

    assert response.json() == {"cancelled": True}
    assert ollama_server.disconnected.wait(3)
    assert model_status(client)["download"] is None


def test_download_error_is_reported(client, ollama_server):
    ollama_server.pull_lines = [{"error": "no space left"}]
    pull(client)

    assert wait_for_download(client, "error")["status"] == "no space left"


@pytest.mark.parametrize("model", ["llama 3", "a;b", "-x"])
def test_only_valid_model_names_can_be_downloaded(client, ollama_server, model):
    assert pull(client, model).status_code == 422
    assert ollama_server.pulled == []


@pytest.mark.parametrize("path", ["/api/models/pull", "/api/models/cancel"])
def test_model_controls_need_the_host_and_stats_own_page(
    client, remote, ollama_server, path
):
    data = {"model": "qwen3.5:9b"}
    client.app.state.downloads.cancel = lambda: pytest.fail("cancelled")

    assert remote.post(path, data=data, headers=PULL).status_code == 403
    assert client.post(path, data=data).status_code == 403
    assert ollama_server.pulled == []
    del client.app.state.downloads.cancel  # shutdown cancels too


def test_stopping_stat_cancels_the_download(fake, db_path, ollama_server):
    ollama_server.pull_lines = ollama_server.pull_lines[:2]
    ollama_server.stall = True
    app = create_app(get_profiler(), fake, db_path)
    with TestClient(app, client=("127.0.0.1", 50000)) as running:
        pull(running)
        deadline = time.monotonic() + 5
        while app.state.downloads.snapshot()["percent"] != 25:
            assert time.monotonic() < deadline
            time.sleep(0.01)

    assert ollama_server.disconnected.wait(3)


def test_analysis_page_offers_model_download_controls(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    for element in ("model-note", "model-download", "download", "download-cancel"):
        assert f'id="{element}"' in page
    assert "/api/models/status" in page and "/api/models/cancel" in page


def test_download_notice_is_on_every_host_page_and_hidden_while_reading(client, fake):
    for page in client.get("/").text, adapt(client, fake).text:
        assert re.search(r'<aside id="download" class="[^"]*\bresearcher\b', page)


def test_other_devices_get_no_download_controls(client, remote):
    page = remote.get("/").text

    assert 'id="download"' not in page and 'id="download-cancel"' not in page


def test_generation_uses_the_same_ollama_server_as_the_model_manager(db_path):
    app = create_app(get_profiler(), None, db_path)
    with TestClient(app):
        client = app.state.adapter._client
        # Rehaul Stage 0: STAT's own client, which sets a time limit per call.
        assert isinstance(client, OllamaChat)
        assert client._url == "http://127.0.0.1:11434"


# --- remote Ollama host ---


@pytest.fixture
def local(monkeypatch):
    """This computer's own address, with nothing listening; restored afterwards."""
    monkeypatch.setattr(ollama_models, "DEFAULT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", "http://127.0.0.1:9")
    return "http://127.0.0.1:9"


def use_ollama(client, url: str, headers=PULL):
    return client.post("/api/ollama", data={"url": url}, headers=headers)


def test_a_remote_server_that_answers_is_used_everywhere(
    db_path, local, ollama_server, monkeypatch
):
    monkeypatch.setattr(ollama_models, "OLLAMA_URL", local)
    app = create_app(get_profiler(), None, db_path)
    with TestClient(app, client=("127.0.0.1", 50000)) as running:
        response = use_ollama(running, ollama_server.url + "/")

        assert response.json() == {"url": ollama_server.url}
        assert app.state.adapter._client._url == ollama_server.url  # OllamaChat
        assert model_status(running)["url"] == ollama_server.url
        assert model_status(running)["ollama_available"] is True

        assert use_ollama(running, " ").json() == {"url": local}
        assert app.state.adapter._client._url == local


def test_an_openai_compatible_server_is_used_for_generation(
    db_path, local, ollama_server, monkeypatch
):
    ollama_server.openai = True
    app = create_app(get_profiler(), None, db_path)
    with TestClient(app, client=("127.0.0.1", 50000)) as running:
        # Typed without /v1: Ollama's route fails, so the /v1 endpoint is found.
        expected = ollama_server.url + "/v1"
        assert use_ollama(running, ollama_server.url).json() == {"url": expected}
        assert isinstance(app.state.adapter._client, OpenAIChat)
        status = model_status(running)
        assert status["url"] == expected and status["downloadable"] is False
        assert status["installed"] == ["qwen3.5:4b"]
        assert pull(running).status_code == 422

        assert use_ollama(running, expected + "/").json() == {"url": expected}
        assert use_ollama(running, " ").json() == {"url": local}
        assert not isinstance(app.state.adapter._client, OpenAIChat)


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("http://127.0.0.1:1", 502),
        ("ftp://gpu-box", 422),
        ("http://user:secret@gpu-box", 422),
        ("http://gpu-box:port", 422),
    ],
)
def test_an_unusable_server_changes_nothing(client, local, url, status):
    response = use_ollama(client, url)

    assert response.status_code == status and response.json()["detail"]
    assert ollama_models.OLLAMA_URL == local


def test_only_the_host_may_choose_the_server(client, remote, ollama_server, local):
    assert use_ollama(remote, ollama_server.url).status_code == 403
    assert use_ollama(client, ollama_server.url, headers={}).status_code == 403
    assert ollama_models.OLLAMA_URL == local
    assert remote.get("/api/models/status").json()["url"] is None


def test_the_server_field_is_offered_to_the_host_only(client, fake, remote):
    fake.replies.extend([OPINION, OPINION])

    page = client.post("/analyze", data={"text": SOURCE}).text

    field = re.search(r'<input[^>]*id="ollama-url"[^>]*>', page).group()
    assert "name=" not in field
    assert 'id="ollama-url"' not in remote.post("/analyze", data={"text": SOURCE}).text


# --- window keys and icon highlights ---


def test_each_window_key_has_ten_quips_and_its_own_animation(client):
    assert list(WINDOW_QUIPS) == ["min", "max", "close"]
    pools = [[*entry["quips"], entry["rare"]] for entry in WINDOW_QUIPS.values()]
    assert [len(pool) for pool in pools] == [10, 10, 10]
    assert len({quip for pool in pools for quip in pool}) == 30

    page = client.get("/").text
    css = client.get("/static/stat.css").text

    assert re.findall(r'data-win="(\w+)"', page)[:3] == ["min", "max", "close"]
    assert "Math.random() < 1 / 50" in page and "[RARE ✦]" in page
    assert "setTimeout(closePopup, 3000)" in page
    assert 'id="status-note"' not in page
    frames = {
        kind: re.search(rf"@keyframes win-{kind} \{{(.*)\}}", css).group(1)
        for kind in WINDOW_QUIPS
    }
    assert len(set(frames.values())) == 3
    for kind in WINDOW_QUIPS:
        assert f".play-{kind} {{ animation: win-{kind} " in css
    assert "translateY(14px) scaleY(.88) scaleX(1.03)" in frames["min"]
    assert "scale(1.035, 1.03) rotate(.6deg)" in frames["max"]
    assert re.findall(r"translateX\((-?\d+)px\)", frames["close"]) == ["-8", "8", "-5", "5"]


def test_action_icons_have_a_white_top_highlight(client):
    page = client.get("/").text
    css = client.get("/static/stat.css").text

    for name in ("arrow", "back", "play", "plus", "history", "download", "power"):
        symbol = re.search(rf'<symbol id="i-{name}".*?</symbol>', page).group()
        assert 'class="glint"' in symbol
    assert ":is(.toolbar, button.primary) .icon { --glint: #fff; }" in css


# --- themes, notifications and offline assets ---


def test_pages_offer_both_themes_and_remember_the_choice(client):
    page = client.get("/").text

    assert '<html lang="en" data-theme="light">' in page
    assert 'id="theme"' in page and 'localStorage.getItem("stat-theme")' in page
    css = client.get("/static/stat.css").text
    for colour in ("#cfd8f3", "#ee8628", "#0c1022", "#8fa2d6", "#f28d35"):
        assert colour in css
    assert ':root[data-theme="dark"]' in css and "prefers-reduced-motion" in css
    assert "gradient" not in css


def test_interface_loads_nothing_from_the_internet(client, fake):
    fake.replies.append(OPINION)
    pages = [
        client.get("/").text,
        client.post("/analyze", data={"text": SOURCE}).text,
        adapt(client, fake).text,
        client.get("/static/stat.css").text,
    ]

    for page in pages:
        assert not re.search(r"""(?:src|href)=["']https?:|url\(["']?https?:|@import""", page)


def test_models_show_status_badges_without_a_second_form_field(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    cards = re.findall(r'<input type="radio" name="model_card" form="none" value="([^"]+)"', page)
    assert cards == ["qwen3.5:4b", "qwen3.5:9b", "qwen2.5:3b"]
    assert "Click to download" in page and 'id="toasts"' in page


def test_result_puts_the_comparison_above_the_reading_panes(client, fake):
    page = adapt(client, fake, i_plus_1="on").text

    assert page.index("What changed") < page.index('id="reading-pane"')
    assert "Copy adapted text</button>" in page
    assert '<span class="badge plus">i+1</span>' in page


LABELS = {
    "control": "No change (control)",
    "experimental_without_i_plus_1": "Experimental without i+1",
    "experimental_i_plus_1": "Experimental i+1",
}


def test_conditions_read_as_plain_english_but_submit_the_stored_values(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    for value, label in LABELS.items():
        assert re.search(
            rf'<option value="{value}" data-help="[^"]+">{re.escape(label)}</option>', page
        )
        assert label in client.get("/").text  # History filter and its records
    assert 'id="condition-help"' in page


@pytest.mark.parametrize("condition", LABELS)
def test_result_names_the_condition_in_plain_english(client, fake, condition):
    fake.replies.append(REWRITE)
    page = adapt(client, fake, condition_group=condition).text

    verification = page[page.index("<h2>Verification</h2>"):]
    assert LABELS[condition] in verification.split("</table>")[0]


def test_setup_groups_list_the_conditions_that_disable_them(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    def off(field: str) -> set[str]:
        """Conditions of every fieldset still open where the field appears."""
        open_groups: list[str] = []
        for tag, rules in re.findall(
            rf'(<fieldset(?: data-off="([^"]*)")?|</fieldset>|name="{field}")', page
        ):
            if tag.startswith("<fieldset"):
                open_groups.append(rules)
            elif tag == "</fieldset>":
                open_groups.pop()
            else:
                return set(" ".join(open_groups).split())
        raise AssertionError(field)

    # Control rows still record the target words; only the level and model are off.
    assert off("protected_keywords") == set()
    assert off("target_level") == {"control"}
    assert off("model") == {"control"}
    assert off("participant_id") == off("condition_group") == set()


def test_the_i_plus_1_checkbox_is_a_locked_indicator_of_the_condition(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    box = re.search(r'<input[^>]*id="i_plus_1"[^>]*>', page).group()
    assert "disabled" in box and "data-lock" in box and "name=" not in box
    assert 'const plus = byId("i_plus_1")' in page
    assert 'plus.checked = condition.value === "experimental_i_plus_1"' in page


DRAWER_TEXT = "He sat near the bank. We must give up on the plan."


def drawer_page(client, fake) -> str:
    fake.replies.append(OPINION | {"suggested_keywords": []})
    return client.post("/analyze", data={"text": DRAWER_TEXT}).text


def test_depth_and_idiom_controls_live_in_the_diagnosis_drawer_not_step_2(client, fake):
    page = drawer_page(client, fake)

    diagnosis, step2 = page.split("Step 2: Set up adaptation")
    assert "Show full A1–C2 word breakdown" in diagnosis
    assert diagnosis.index("Show full A1–C2") < diagnosis.index(
        "Show vocabulary depth &amp; idioms (WSD / MWE)"
    )
    assert 'id="depth-drawer"' in diagnosis and "<details" in diagnosis
    assert 'id="depth-drawer" data-detected' in diagnosis and " open" not in (
        re.search(r'<details[^>]*id="depth-drawer"[^>]*>', diagnosis).group()
    )
    assert "Vocabulary-depth targets" not in page
    assert "Idioms and phrasal verbs" not in step2


def test_the_drawer_table_has_four_columns_and_three_treatments(client, fake):
    page = drawer_page(client, fake)

    drawer = page[page.index('id="depth-drawer"'):]
    header = re.search(r"<tr>(.*?)</tr>", drawer, re.S).group(1)
    assert re.findall(r">([^<]+)</th>", header) == [
        "Item", "Type &amp; POS", "Active meaning", "Treatment"
    ]
    row = re.search(r'<tr data-item="give up".*?</tr>', drawer, re.S).group()
    assert "Idiom / MWE · VERB" in row
    meaning = re.search(r'<input type="text" class="meaning" value="([^"]+)"', row)
    assert meaning and len(meaning.group(1)) > 3  # prefilled with the WordNet gloss
    assert re.findall(r'<input type="radio"[^>]*value="(\w+)"', row) == [
        "auto", "keep", "comma"
    ]
    assert re.search(r'value="auto" checked', row)
    assert "Explain in commas" in row and "Keep untouched" in row
    assert 'id="gloss-counter"' in drawer and "0 / 3 comma glosses used" in drawer


def test_the_drawer_row_carries_the_facts_the_gate_needs(client, fake):
    page = drawer_page(client, fake)

    row = re.search(r'<tr data-item="give up"[^>]*>', page).group()
    assert 'data-opaque="1"' in row and 'data-transparent="0"' in row
    assert "MAX_COMMA = 3," in page
    assert "Limit of ${MAX_COMMA} comma glosses reached." in page
    assert "Comma gloss off: " in page


def test_the_drawer_choices_are_sent_as_one_json_field(client, fake):
    page = drawer_page(client, fake)

    assert 'name="item_treatments"' in page
    assert "form.elements.item_treatments.value = JSON.stringify(drawerChoices())" in page


def test_discipline_can_be_corrected_and_is_sent_with_the_adaptation(client, fake):
    fake.replies.append(OPINION)

    page = client.post("/analyze", data={"text": SOURCE}).text

    field = re.search(r'<input[^>]*id="discipline"[^>]*>', page).group()
    assert 'value="Applied Linguistics"' in field
    assert 'name="discipline"' in field and 'form="adapt-form"' in field
    assert 'id="adapt-form"' in page


def test_the_confirmed_discipline_is_logged_and_shown(client, fake):
    result = adapt(client, fake, discipline="  Space   & Science ").text

    (row,) = export(client)
    assert row["discipline"] == "Space & Science"
    assert '<td id="result-discipline">Space &amp; Science</td>' in result


def test_discipline_is_general_when_the_model_cannot_tell(client, fake):
    fake.replies.append(ConnectionError("refused"))

    page = client.post("/analyze", data={"text": SOURCE}).text

    field = re.search(r'<input[^>]*id="discipline"[^>]*>', page).group()
    assert 'value="General"' in field
    assert "Applied Linguistics" not in page
    result = adapt(client, fake).text
    assert '<td id="result-discipline">General</td>' in result


@pytest.mark.parametrize("step", [1, 2, 3])
def test_every_step_has_edge_navigation_and_keeps_a_draft(client, fake, step):
    if step == 1:
        page = client.get("/").text
    elif step == 2:
        fake.replies.append(OPINION)
        page = client.post("/analyze", data={"text": SOURCE}).text
    else:
        page = adapt(client, fake).text

    assert f'<main data-step="{step}">' in page
    for element in ('id="back"', 'id="forward"', 'id="paste-template"', "sessionStorage"):
        assert element in page
    assert re.search(r'<nav class="[^"]*\bresearcher\b', page)
    assert re.search(r'<footer class="[^"]*\bresearcher\b', page)


def test_result_can_edit_a_copy_of_the_logged_text(client, fake):
    page = adapt(client, fake).text

    box = re.search(r'<textarea id="edit-box"[^>]*>(.*?)</textarea>', page, re.S)
    assert html.unescape(box.group(1)) == REWRITE["adapted_text"]
    assert "name=" not in box.group().split(">")[0]
    assert 'data-original="20"' in page and ">Edit adapted text</button>" in page


def test_history_panel_can_be_filtered(client):
    page = client.get("/").text

    assert 'id="history-search"' in page
    assert re.findall(r'name="history_condition" value="([^"]*)"', page) == [
        "", "control", "experimental_without_i_plus_1", "experimental_i_plus_1",
    ]


# --- necessity-gated comma glosses, end to end ---


def treatments(*items, confirmed=False) -> str:
    return json.dumps(
        [{"item": i, "treatment": t, "meaning": m, "confirmed": confirmed}
         for i, t, m in items]
    )  # fmt: skip


def test_a_drawer_item_kept_untouched_is_protected_and_shown_as_untouched(client, fake):
    page = adapt(
        client, fake,
        item_treatments=treatments(("abandon", "keep", "to give something up"), confirmed=True),
    ).text  # fmt: skip

    (row,) = export(client)
    assert "abandon" in json.loads(row["target_vocabulary_lemmas"])
    assert json.loads(row["comma_glossed_items"]) == []
    assert ">untouched<" in page and "researcher-confirmed" in page
    assert "to give something up" in page


def test_a_gated_comma_gloss_is_logged_as_comma_glossed(client, fake):
    glossed = {
        "adapted_text": "The careful researchers chose to abandon the plausible, "
        "easy to believe, plan, because the weather was truly awful and their dog "
        "was sick."
    }
    fake.replies += [glossed, glossed]

    page = client.post(
        "/adapt",
        data=FORM | {
            "target_level": "A2+",
            "protected_keywords": "",
            "item_treatments": treatments(("plausible", "comma", "")),
        },
    ).text

    (row,) = export(client)
    assert json.loads(row["comma_glossed_items"]) == ["plausible"]
    assert json.loads(row["glossed_keywords"]) == ["plausible"]
    assert ">comma gloss<" in page and "1 / 3 requested" in page


def test_an_ineligible_comma_request_is_downgraded_with_a_warning(client, fake):
    page = adapt(
        client, fake, target_level="C1", item_treatments=treatments(("dog", "comma", ""))
    ).text

    (row,) = export(client)
    assert json.loads(row["comma_glossed_items"]) == []
    assert "not explained in commas" in page


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"item_treatments": treatments(
                ("plausible", "comma", ""), ("abandon", "comma", ""),
                ("dog", "comma", ""), ("weather", "comma", ""),
            )},
            "At most 3",
        ),
        (
            {"condition_group": "control",
             "item_treatments": treatments(("plausible", "comma", ""))},
            "control",
        ),
        ({"item_treatments": "{not json"}, "not valid"),
        ({"item_treatments": treatments(("plausible", "bold", ""))}, "not valid"),
    ],
)
def test_bad_drawer_choices_are_rejected_before_anything_is_logged(
    client, fake, overrides, message
):
    response = client.post("/adapt", data=FORM | overrides)

    assert response.status_code == 422
    assert message in response.text
    assert fake.calls == [] and export(client) == []


def test_control_logs_the_unchanged_text_with_full_profiling(client, fake):
    response = client.post("/adapt", data=FORM | {"condition_group": "control"})

    assert response.status_code == 200 and fake.calls == []
    (row,) = export(client)
    assert row["adapted_text"] == SOURCE
    assert row["i_plus_1"] == "0" and row["slm_model_name"] == "none"
    assert row["comma_glossed_items"] == "[]"
    for column in ("source_lexical_score", "adapted_polysemy_score", "adapted_mwe_density"):
        assert row[column] != ""


def test_earlier_condition_values_keep_a_readable_label(client, fake):
    page = client.get("/").text

    assert "General Level Rewrite (No Glosses), earlier version" in page


def test_the_drawer_shows_a_wrapped_meaning_with_a_pencil_and_a_hidden_input(client, fake):
    page = drawer_page(client, fake)

    row = re.search(r'<tr data-item="give up".*?</tr>', page, re.S).group()
    assert '<span class="meaning-text">' in row and 'class="pencil"' in row
    editor = re.search(r'<span class="meaning-edit" hidden>(.*?)</span>', row, re.S).group(1)
    assert 'class="meaning"' in editor and 'class="confirm"' in editor
    assert row.count('class="meaning"') == 1  # the one input the form reads


def test_the_pencil_edit_updates_the_text_and_the_submitted_value(client, fake):
    page = drawer_page(client, fake)

    assert 'meaning: row.querySelector(".meaning").value.trim()' in page
    assert "text.textContent = input.value;" in page
    assert 'input.setAttribute("value", input.value);' in page
    assert 'event.key === "Escape"' in page and "Enter must not start an adaptation" in page
    assert ".meaning-text { display: inline;" in client.get("/static/stat.css").text


def test_an_edited_meaning_is_logged_intact(client, fake):
    meaning = "to stop trying, even when hard"
    page = adapt(
        client, fake, item_treatments=treatments(("abandon", "keep", meaning), confirmed=True)
    ).text

    assert meaning in page and "researcher-confirmed" in page


def test_an_unconfirmed_drawer_meaning_is_neither_sent_nor_shown_as_confirmed(client, fake):
    meaning = "to leave behind for good"
    page = adapt(client, fake, item_treatments=treatments(("abandon", "keep", meaning))).text

    assert "researcher-confirmed" not in page
    assert all(meaning not in m["content"] for c in fake.calls for m in c["messages"])


def test_the_drawer_posts_whether_a_meaning_was_confirmed(client, fake):
    page = drawer_page(client, fake)

    assert 'confirmed: row.dataset.confirmed === "1",' in page
    assert 'choice.treatment !== "auto" || choice.confirmed' in page
    assert 'row.dataset.confirmed = "1";' in page
    row = re.search(r'<tr data-item="give up".*?</tr>', page, re.S).group()
    assert '<span class="badge confirmed-badge" hidden>confirmed</span>' in row
    assert "Only a meaning you edited or confirmed" in page


def test_the_gate_is_reevaluated_on_target_and_condition_changes(client, fake):
    page = drawer_page(client, fake)

    assert "const detected = LEVELS.indexOf(drawer.dataset.detected);" in page
    assert 'row.dataset.opaque === "1" && step < detected' in page
    assert "Number(row.dataset.band) < MIN_BAND" in page
    assert "Below B1: A1 and A2 words are never explained in commas." in page
    assert 'if (field.id === "target_level"' in page and "showSetup();" in page
    assert 'if (field.id === "condition_group") { showSetup(); render(); }' in page
    assert "The text right after it already explains it." in page


def test_other_pos_words_never_reach_the_drawer(client, fake):
    fake.replies.append(OPINION | {"suggested_keywords": []})
    page = client.post(
        "/analyze", data={"text": "The monitored patients rested. The shipping costs rose."}
    ).text

    assert 'data-item="monitored"' not in page and 'data-item="shipping"' not in page
    assert "Other POS" not in page


def test_the_unselected_custom_model_card_hides_its_badge_and_shows_a_clean_placeholder(client, fake):
    page = drawer_page(client, fake)
    css = client.get("/static/stat.css").text

    assert 'placeholder="e.g., mistral:7b"' in page and "Exact name on the server" in page
    assert '<span class="badge" id="custom-badge" hidden>' in page
    assert "badge.hidden = !card.value && !(card.checked && model.name);" in page
    assert ".badge[hidden] { display: none; }" in css


def test_the_drawer_note_says_single_words_below_b1_are_excluded(client, fake):
    page = drawer_page(client, fake)

    assert "Single words below B1 (A1/A2) are excluded from comma explanations" in page
    assert 'data-mwe="1"' in page and 'row.dataset.mwe !== "1"' in page


# --- Step 1 text repairs (Session 2, Part A) ---

PDF_SOURCE = (
    "The ﬁrst in¯uence on learners is input. Individual dierences matter, and "
    "a non- ideological text helps. She ate a McMuffin®."
)


def test_analysis_lists_text_repairs_with_undo_and_measures_the_repaired_text(client, fake):
    fake.replies.append(OPINION)
    page = client.post("/analyze", data={"text": PDF_SOURCE}).text

    assert "Text repairs" in page
    for before, after in (("ﬁrst", "first"), ("in¯uence", "influence"),
                          ("non- ideological", "non-ideological")):
        assert f"{before}</span> → <span" in page and f">{after}</span>" in page
    assert page.count('class="repair-undo"') == 3
    for kind in ("ligature character spelled out", "hyphen split by a line break joined",
                 "letters lost with a ligature"):
        assert kind in page
    assert page.count('class="repair-accept"') == 1  # "dierences" is only suggested
    source = re.search(r'<textarea name="source_text" data-source hidden>(.*?)</textarea>',
                       page, re.S)[1]
    assert html.unescape(source) == (
        "The first influence on learners is input. Individual dierences matter, and "
        "a non-ideological text helps. She ate a McMuffin®."
    )
    assert "McMuffin®" in html.unescape(page)


def test_analysis_shows_no_repair_list_for_a_clean_text(client, fake):
    fake.replies.append(OPINION)
    page = client.post("/analyze", data={"text": SOURCE}).text
    assert "Text repairs" not in page
    assert 'name="text_repairs" value="[]"' in page


def test_undoing_one_repair_and_accepting_a_suggestion_reanalyses_the_text(client, fake):
    fake.replies.append(OPINION)
    page = client.post(
        "/analyze", data={"text": PDF_SOURCE, "repair_flips": "1,2"}
    ).text
    source = html.unescape(
        re.search(r'<textarea name="source_text" data-source hidden>(.*?)</textarea>',
                  page, re.S)[1]
    )
    assert "in¯uence" in source and "differences" in source and "first" in source
    repairs = json.loads(html.unescape(
        re.search(r'name="text_repairs" value="([^"]*)"', page)[1]
    ))
    assert [(r["before"], r["applied"]) for r in repairs] == [
        ("ﬁrst", True), ("in¯uence", False), ("dierences", True),
        ("non- ideological", True),
    ]
    # The undo buttons post the pasted text with the new set of reversed items.
    assert html.unescape(PDF_SOURCE) in html.unescape(page)
    assert 'name="repair_flips" value="2"' in page  # redo item 1
    assert 'name="repair_flips" value="1"' in page  # decline item 2 again


@pytest.mark.parametrize(
    "condition", ["control", "experimental_without_i_plus_1", "experimental_i_plus_1"]
)
def test_the_approved_text_is_the_source_for_every_condition(client, fake, condition):
    repairs = [{"kind": "ligature", "before": "ﬁrst", "after": "first", "count": 1,
                "applied": True}]
    adapt(client, fake, condition_group=condition, text_repairs=json.dumps(repairs))

    (row,) = export(client)
    assert row["source_text"] == SOURCE
    assert row["source_text_id"] == hashlib.sha256(SOURCE.encode()).hexdigest()[:16]
    assert json.loads(row["text_repairs"]) == repairs
    if condition == "control":
        assert row["adapted_text"] == SOURCE


def test_adaptation_without_a_repair_list_logs_it_as_missing(client, fake):
    adapt(client, fake)
    (row,) = export(client)
    assert row["text_repairs"] == ""


def test_invalid_repair_list_is_rejected(client, fake):
    response = client.post(
        "/adapt", data=FORM | {"condition_group": "control", "text_repairs": "{oops"}
    )
    assert response.status_code == 422
    assert export(client) == []


# --- Base and effective targets, Target Fit (Session 2, Part C) ---


def row_text(page: str, header: str) -> str:
    """The plain text of the Verification row with this header, as a browser shows it."""
    match = re.search(rf'<th scope="row">{re.escape(header)}</th><td[^>]*>(.*?)</td>', page, re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", match[1])).split())


def test_step_2_shows_the_base_and_effective_target_before_generating(client, fake):
    fake.replies.append(OPINION)
    page = client.post("/analyze", data={"text": SOURCE}).text
    level = get_profiler().diagnose(SOURCE).overall_level

    readout = re.search(r'<p id="target-readout"[^>]*>(.*?)</p>', page, re.S)
    assert readout and 'aria-live="polite"' in readout[0]
    assert f'data-detected="{level}"' in page
    # The browser fills the line in; the script that does so names its parts.
    for words in ("Base ", "Effective ", "(i+1 adds one half-step)", "detected level"):
        assert words in page


def test_result_shows_base_and_effective_targets_and_the_fit_of_this_text(client, fake):
    page = adapt(client, fake).text  # i+1, base B1

    assert row_text(page, "Base target") == "B1"
    assert row_text(page, "Effective target") == "B1+ (i+1 adds one half-step)"
    fit = row_text(page, "Target fit")
    assert re.fullmatch(r"(Exact|Close|Off) \([+-]?\d+ half-steps?\)", fit.split(" This ")[0])
    assert "describes this one text" in page
    assert "Base B1 → Effective B1+" in html.unescape(page)


def test_result_names_the_detected_level_when_no_base_was_chosen(client, fake):
    fake.replies.extend([REWRITE] * 4)
    page = client.post(
        "/adapt", data=FORM | {"target_level": "", "condition_group": "experimental_without_i_plus_1"}
    ).text
    level = get_profiler().diagnose(SOURCE).overall_level

    assert row_text(page, "Base target") == f"none (detected level {level} used)"
    assert row_text(page, "Effective target") == level


def test_control_result_has_no_target_or_fit(client, fake):
    page = adapt(client, fake, condition_group="control").text

    assert row_text(page, "Base target") == "none (control)"
    assert row_text(page, "Effective target") == "none (control)"
    assert "Target fit" not in page


# --- Pair check and measurement version (Session 2, Part D) ---


def test_adaptations_log_the_measurement_version(client, fake):
    adapt(client, fake)
    (row,) = export(client)
    assert row["measurement_version"] == str(MEASUREMENT_VERSION) == "2"


def test_first_experimental_text_has_no_partner_yet(client, fake):
    page = adapt(client, fake).text  # i+1, nothing else logged

    assert row_text(page, "Pair check").startswith(
        "No partner yet: no “without i+1” text of this source with the same base "
        "target, model, protected keywords and measurement version"
    )


def test_pair_check_shows_both_scores_and_the_gap(client, fake):
    adapt(client, fake, condition_group="experimental_without_i_plus_1")
    page = adapt(client, fake).text  # the same rewrite: no level step, no gap

    text = row_text(page, "Pair check")
    assert re.fullmatch(
        r"Fail: i\+1 text (\S+) \((\d\.\d\d)\) against “without i\+1” text \1 \(\2\), "
        r"\+0 level steps, gap \+0\.00\. Passing needs at least \+1 level step and a "
        r"gap of at least \+0\.25\.",
        text,
    ), text


def test_texts_with_other_keywords_are_not_partners(client, fake):
    adapt(client, fake, condition_group="experimental_without_i_plus_1",
          protected_keywords="plausible")
    page = adapt(client, fake).text  # keywords: plausible, dog

    assert row_text(page, "Pair check").startswith("No partner yet")


def test_control_shows_no_pair_check(client, fake):
    page = adapt(client, fake, condition_group="control").text
    assert "Pair check" not in page


# --- no accidental explanations (Session 3) ---


def test_analysis_offers_auto_explain_unticked(client, fake):
    fake.replies.append(OPINION)
    page = client.post("/analyze", data={"text": SOURCE}).text

    box = re.search(r'<input type="checkbox" id="auto_explain"[^>]*>', page).group()
    assert "checked" not in box
    assert "Explain restored keywords automatically" in page


@pytest.mark.parametrize(
    ("overrides", "logged"),
    [({}, "0"), ({"auto_explain": "1"}, "1"), ({"condition_group": "control"}, "")],
)
def test_the_auto_explain_setting_is_logged(client, fake, overrides, logged):
    adapt(client, fake, **overrides)
    assert export(client)[0]["auto_explain_restored"] == logged


# --- review and approve (Session 3) ---

TICKS = {
    "no_added_sentences": "1", "no_missing_details": "1", "no_changed_facts": "1",
    "no_broken_fixed_expressions": "1",
}
STAT_PAGE = {"X-STAT-Request": "1"}
EDITED = (
    "The careful researchers chose to stop the plausible plan, because the weather "
    "was truly awful and their dog was sick."
)


def raw_row(db_path, event_id: int) -> tuple:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()


def approve(client, event_id, text, **overrides):
    form = {"event_id": event_id, "reviewer_id": "R01", "text": text, **TICKS}
    return client.post("/approve", data=form | overrides, headers=STAT_PAGE)


def test_approve_appends_a_linked_event_and_leaves_the_raw_row_unchanged(client, fake, db_path):
    first = event_id(adapt(client, fake))
    before = raw_row(db_path, first)

    response = approve(client, first, EDITED)

    assert response.status_code == 200, response.text
    assert raw_row(db_path, first) == before  # byte for byte
    rows = export(client)
    raw, approval = rows
    assert approval["event_type"] == "approval"
    assert approval["ref_event_id"] == str(first)
    assert approval["adapted_text"] == EDITED
    assert approval["reviewer_id"] == "R01" and approval["text_edited"] == "1"
    assert json.loads(approval["review_checklist"]) == {k: True for k in TICKS}
    assert approval["adapted_level"] and float(approval["adapted_composite_score"]) > 0
    assert approval["adapted_word_count"] == str(len(EDITED.split()))
    assert json.loads(approval["keyword_outcomes"]) == [
        {"lemma": "plausible", "survived": True}, {"lemma": "dog", "survived": True},
    ]
    assert isinstance(json.loads(approval["warnings"]), list)
    data = response.json()
    assert data["approved"]["adapted_word_count"] == len(EDITED.split())
    assert data["edited"] is True


@pytest.mark.parametrize("missing", list(TICKS))
def test_approval_needs_all_four_ticks(client, fake, missing):
    first = event_id(adapt(client, fake))

    response = approve(client, first, EDITED, **{missing: ""})

    assert response.status_code == 422
    assert len(export(client)) == 1


@pytest.mark.parametrize("reviewer", ["", "Ann Smith", "a@b.c"])
def test_approval_needs_a_reviewer_code(client, fake, reviewer):
    first = event_id(adapt(client, fake))
    assert approve(client, first, EDITED, reviewer_id=reviewer).status_code == 422


def test_approval_is_refused_without_the_stat_page_header(client, fake):
    first = event_id(adapt(client, fake))
    form = {"event_id": first, "reviewer_id": "R01", "text": EDITED, **TICKS}
    assert client.post("/approve", data=form).status_code == 403


def test_control_can_be_approved_but_not_edited(client, fake):
    page = adapt(client, fake, condition_group="control")
    first = event_id(page)
    assert 'id="edit"' not in page.text

    assert approve(client, first, EDITED).status_code == 422
    response = approve(client, first, SOURCE)
    assert response.status_code == 200
    assert export(client)[1]["text_edited"] == "0"


def test_edit_approve_then_read_shows_the_approved_text(client, fake, db_path):
    first = event_id(adapt(client, fake))
    raw = raw_row(db_path, first)
    approval_id = approve(client, first, EDITED).json()["approval_id"]

    response = client.post("/reading", data={
        "event_id": first, "shown_event_id": approval_id,
        "reading_duration_ms": 900, "interaction_count": 1,
    })

    assert response.status_code == 200
    reading = export(client)[-1]
    assert reading["event_type"] == "reading" and reading["ref_event_id"] == str(first)
    assert reading["adapted_text"] == EDITED
    assert (reading["shown_version"], reading["shown_event_id"]) == ("approved", str(approval_id))
    assert reading["reviewer_id"] == ""
    assert raw_row(db_path, first) == raw


def test_without_an_approval_the_reading_shows_the_raw_text(client, fake):
    first = event_id(adapt(client, fake))
    client.post("/reading", data={
        "event_id": first, "shown_event_id": first,
        "reading_duration_ms": 900, "interaction_count": 0,
    })
    raw, reading = export(client)
    assert (reading["shown_version"], reading["shown_event_id"]) == ("raw", str(first))
    assert reading["adapted_text"] == raw["adapted_text"]


def test_a_second_approval_adds_an_event_and_the_latest_counts(client, fake):
    first = event_id(adapt(client, fake))
    one = approve(client, first, EDITED).json()["approval_id"]
    two = approve(client, first, EDITED.replace("truly awful", "very bad")).json()["approval_id"]

    stale = client.post("/reading", data={
        "event_id": first, "shown_event_id": one,
        "reading_duration_ms": 1, "interaction_count": 0,
    })
    assert stale.status_code == 409
    client.post("/reading", data={
        "event_id": first, "shown_event_id": two,
        "reading_duration_ms": 1, "interaction_count": 0,
    })
    rows = export(client)
    assert [r["event_type"] for r in rows] == ["adaptation", "approval", "approval", "reading"]
    assert "very bad" in rows[-1]["adapted_text"]


def test_result_page_has_the_review_checklist_and_reading_guard(client, fake):
    page = adapt(client, fake).text

    for label in (
        "No added sentences", "No missing details", "No changed facts",
        "No broken fixed expressions", "Approve final text", 'id="reviewer_id"',
        "Approve or undo your edits first", 'fetch("/approve"', "shown_event_id",
        "Shows: raw generated text (not approved)",
    ):
        assert label in page
    assert re.search(r'<button type="button" id="approve"[^>]*disabled', page)


def test_old_rows_still_open_and_export(tmp_path):
    # The schema of the researcher's laptop log (rows 1-7), before Sessions 2 and 3.
    path = tmp_path / "study_records.db"
    before = list(COLUMNS).index("warnings") + 1
    old = {name: kind for name, kind in list(COLUMNS.items())[:before]}
    connection = sqlite3.connect(path)
    with connection:
        connection.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            + ", ".join(f"{name} {kind}" for name, kind in old.items()) + ")"
        )
        record = {
            name: 1 if "INTEGER" in kind else "x"
            for name, kind in old.items() if "NOT NULL" in kind
        } | {"event_type": "adaptation", "condition_group": "experimental_i_plus_1",
             "target_vocabulary_lemmas": "[]", "adapted_text": "Old text.",
             "source_text": "Old source.",
             "session_timestamp_utc": "2026-12-16T10:00:00.000+00:00"}
        connection.execute(
            f"INSERT INTO events ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
            list(record.values()),
        )
    connection.close()
    app = create_app(profiler=get_profiler(), client=FakeOllama(), db_path=path)
    with TestClient(app, client=("127.0.0.1", 50000)) as local:
        assert local.get("/api/history/1").json()["approvals"] == []
        (row,) = export(local)
        assert local.get("/admin/export.xlsx").status_code == 200
    assert row["adapted_text"] == "Old text."
    assert row["auto_explain_restored"] == row["reviewer_id"] == row["shown_version"] == ""


# --- Session 4: descriptive measures on screen and in the log ---


def section(page: str, marker: str) -> str:
    """The HTML of the <details> block whose id is `marker`."""
    start = page.index(f'id="{marker}"')
    return page[start : page.index("</details>", start)]


def test_step_2_shows_one_lexical_sophistication_strip(client, fake):
    fake.replies.append(OPINION)
    page = client.post("/analyze", data={"text": SOURCE}).text
    assert page.count("Lexical sophistication") == 1
    for label in ("Lexical score (of 6)", "B2–C2 content tokens (%)", "Mean Zipf, content words"):
        assert label in page
    assert "MTLD" not in page and "Polysemous" not in page


def test_step_3_rows_describe_the_raw_text_in_every_table(client, fake):
    page = adapt(client, fake).text
    changes = page[page.index('id="changes"') : page.index('class="card versus"')]
    assert changes.count("After: raw text") == 3  # main, description, exploratory
    assert "After: approved text" not in changes
    main = changes[: changes.index('id="text-description"')]
    for label in ("Lexical score (of 6)", "part of the composite, includes target words",
                  "B2–C2 content tokens (%)", "Mean Zipf frequency, content words"):
        assert label in main
    assert main.index("Composite score (of 6)") < main.index("Lexical score (of 6)")


def test_polysemy_appears_only_in_the_collapsed_exploratory_section(client, fake):
    page = adapt(client, fake).text
    exploratory = section(page, "exploratory-cues")
    assert "Automatic sense guesses are often wrong. Check by hand." in exploratory
    assert "Polysemous content words (%)" in exploratory
    assert page.count("Polysemous content words (%)") == 1
    assert page.count("Secondary-sense usages") == 1
    assert "<details class=\"block\" id=\"exploratory-cues\">" in page  # closed
    assert "Exploratory cues - unverified, not results" in page


def test_text_description_is_collapsed_and_mtld_is_never_shown(client, fake):
    page = adapt(client, fake).text
    description = section(page, "text-description")
    assert "Text description (not CEFR results)" in description
    for label in ("MATTR-50, all words", "MATTR-50, content words",
                  "Adjacent-sentence content overlap", "Repeated content words (%)",
                  "Connectives per 100 words"):
        assert label in description
    assert "surface lexical/topic overlap, not discourse cohesion" in description
    assert "MTLD" not in page


def test_approving_switches_every_row_to_the_approved_text(client, fake):
    response = adapt(client, fake)
    page = response.text
    data = approve(client, event_id(response), EDITED).json()
    changes = data["changes_html"]
    assert changes.count("After: approved text") == 3
    assert "After: raw text" not in changes
    raw_labels = re.findall(r'<th scope="row">([^<]+)', page[page.index('id="changes"'):page.index('class="card versus"')])
    assert re.findall(r'<th scope="row">([^<]+)', changes) == raw_labels
    words = f"{len(EDITED.split())} ("
    assert words in changes  # the Words row now counts the approved text
    assert "byId(\"changes\").innerHTML = data.changes_html" in page


def test_measures_are_stored_for_source_raw_and_approved_texts(client, fake):
    first = event_id(adapt(client, fake))
    approve(client, first, EDITED)
    raw, approval = export(client)
    assert raw["source_mattr50_all_full"] == ""  # 20 words: MATTR-50 needs 50
    assert raw["source_b2_c2_token_pct_full"] != ""
    for row in (raw, approval):
        assert json.loads(row["adapted_target_counts"]) == {"plausible": 1, "dog": 1}
        assert row["adapted_connectives_per_100"] != ""
        assert row["adapted_b2_c2_token_pct_full"] != ""
    assert raw["source_target_counts"] != ""
    assert approval["adapted_lexical_score"] != ""


def test_every_descriptive_measure_has_a_nullable_column():
    from thesis_tool.descriptive import MEASURES

    for prefix in ("source", "adapted"):
        for name in MEASURES:
            assert "NOT NULL" not in COLUMNS[f"{prefix}_{name}"]


# --- Session 4b: Step 3 describes one text version at a time ---

# EDITED without the protected keyword "plausible".
KEYWORD_GONE = EDITED.replace("the plausible plan", "the likely plan")
SHOWN = ("warnings", "shown-measures", "keywords", "alignment", "approved-measures")


def part(page: str, name: str) -> str:
    """The inner HTML of the Step 3 part `name`, between its two markers."""
    start = page.index(f'<div id="{name}"')
    start = page.index(">", start) + 1
    return page[start : page.index(f"<!-- /{name} -->", start)]


def keyword_row(fragment: str, keyword: str) -> str:
    row = re.search(rf"<tr>\s*<td>{keyword}\b.*?</tr>", fragment, re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", row.group())).split())


def visible(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def test_after_approval_every_shown_value_describes_the_approved_text(client, fake):
    response = adapt(client, fake)
    first = event_id(response)
    assert keyword_row(part(response.text, "keywords"), "plausible").endswith("yes")

    data = approve(client, first, KEYWORD_GONE).json()

    sections = data["sections"]
    gone = keyword_row(sections["keywords"], "plausible")
    assert gone.endswith("NO") and " none " in f" {gone} "  # no comma gloss detected
    assert keyword_row(sections["keywords"], "dog").endswith("yes")
    words = len(KEYWORD_GONE.split())
    assert f"20 → {words}" in visible(sections["shown-measures"])
    assert "Protected keywords missing after adaptation: plausible." in visible(
        sections["warnings"]
    )
    compared = visible(sections["approved-measures"])
    assert "Raw (generated)" in compared and "Approved" in compared
    # The same values after a reload, from History, and from the shown text.
    reloaded = client.get(f"/result/{first}")
    assert reloaded.status_code == 200
    for name in SHOWN:
        assert part(reloaded.text, name) == sections[name], name
    assert f'data-shown-event-id="{data["approval_id"]}"' in reloaded.text
    assert "Shows: approved text" in reloaded.text
    history = client.get(f"/api/history/{first}").json()
    assert history["shown"]["approval_id"] == data["approval_id"]
    assert history["shown"]["text"] == KEYWORD_GONE
    for name in SHOWN:
        assert history["shown"]["sections"][name] == sections[name], name


def test_a_second_approval_replaces_every_shown_value(client, fake):
    first = event_id(adapt(client, fake))
    approve(client, first, KEYWORD_GONE)

    data = approve(client, first, EDITED).json()

    assert keyword_row(data["sections"]["keywords"], "plausible").endswith("yes")
    assert "missing after adaptation" not in data["sections"]["warnings"]
    reloaded = client.get(f"/result/{first}").text
    for name in SHOWN:
        assert part(reloaded, name) == data["sections"][name], name


def test_before_approval_a_reload_shows_the_raw_text(client, fake):
    response = adapt(client, fake)
    first = event_id(response)

    reloaded = client.get(f"/result/{first}").text

    assert "Shows: raw generated text (not approved)" in reloaded
    assert keyword_row(part(reloaded, "keywords"), "plausible").endswith("yes")
    assert part(reloaded, "approved-measures") == ""
    assert "history.replaceState" in response.text and "/result/" in response.text


def test_the_result_page_stays_on_the_host_computer(client, fake, remote):
    first = event_id(adapt(client, fake))
    assert remote.get(f"/result/{first}").status_code == 403
    assert client.get("/result/99").status_code == 404


def test_sentences_are_shown_side_by_side_and_an_invented_one_is_unmatched(client, fake):
    invented = f"{REWRITE['adapted_text']} Everyone sang a song at the party."
    fake.replies += [{"adapted_text": invented}] * 3

    page = client.post("/adapt", data=FORM).text

    aligned = part(page, "alignment")
    assert page.index('id="alignment"') < page.index('class="checklist"')
    assert "Source and adapted, sentence by sentence" in page
    assert "The matching is automatic and can be wrong." in page
    assert "Source sentence" in aligned and "Adapted sentence(s)" in aligned
    row = re.search(r"<tr[^>]*>(?:(?!</tr>).)*Everyone sang a song(?:(?!</tr>).)*</tr>", aligned, re.S)
    assert "no clear match in the source" in row.group()
    assert "researchers" in visible(aligned)  # the matched pair is shown too


def test_the_alignment_follows_the_approved_text(client, fake):
    first = event_id(adapt(client, fake))
    data = approve(client, first, f"{EDITED} Everyone sang a song.").json()

    aligned = data["sections"]["alignment"]
    assert "Everyone sang a song." in aligned and "no clear match in the source" in aligned


def test_automatic_meanings_are_labelled_as_not_sent(client, fake):
    confirmed = treatments(("plausible", "keep", "seeming likely to be true"), confirmed=True)
    page = adapt(client, fake, item_treatments=confirmed).text

    table = part(page, "keywords")
    assert "Sense / confirmed meaning" in table
    assert "researcher-confirmed" in keyword_row(table, "plausible")
    assert "(auto, not sent)" not in keyword_row(table, "plausible")
    assert "(auto, not sent)" in keyword_row(table, "dog")


def test_every_shown_text_is_escaped(client, fake):
    first = event_id(adapt(client, fake))
    data = approve(client, first, f"{EDITED} <b>Bold</b> & <script>x</script>.").json()

    for name in ("alignment", "warnings", "keywords", "shown-measures"):
        assert "<script>" not in data["sections"][name]
    assert "&lt;b&gt;Bold&lt;/b&gt;" in data["sections"]["alignment"]
