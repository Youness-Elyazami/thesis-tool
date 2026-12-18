"""Session 4 exports: descriptive measures in Excel, the raw CSV, PSPP and .txt files."""

import csv
import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from fakes import FakeOllama
from thesis_tool import exporter, pspp
from thesis_tool.app import create_app
from thesis_tool.descriptive import MEASURES
from thesis_tool.profiler import get_profiler
from thesis_tool.storage import StudyStore, text_file_id

# Long enough (over 50 content words) for the 50-word MATTR windows.
MONDAY = (
    "\n\nOn Monday morning the sun returned. The team packed cameras, maps, warm coats, "
    "sandwiches and notebooks, drove to the northern lake, counted ducks, geese, herons "
    "and swans, measured the water temperature, photographed nests near tall reeds and "
    "wrote careful reports before driving home through quiet green hills."
)
SOURCE = (
    "The meticulous researchers decided to abandon the plausible plan because their "
    "dog was sick and the weather was very bad.\n\nThey had planned a long walk along "
    "the river to count birds, but the rain did not stop. Instead, they stayed inside, "
    "read old notes about the birds and talked about a better plan for the next week."
    + MONDAY
)
REWRITE = {
    "adapted_text": "The careful researchers chose to stop the plausible plan because "
    "their dog was sick and the weather was very bad.\n\nThey wanted a long walk by the "
    "river to count birds, but the rain did not stop. So they stayed inside, read old "
    "notes about the birds and talked about a better plan for the next week."
    + MONDAY
}
APPROVED = REWRITE["adapted_text"].replace("careful", "careful young")
FORM = {
    "source_text": SOURCE,
    "target_level": "B1",
    "protected_keywords": "plausible, dog",
    "participant_id": "P001",
    "condition_group": "experimental_i_plus_1",
    "discipline": "Applied Linguistics",
}
TICKS = {
    "no_added_sentences": "1", "no_missing_details": "1", "no_changed_facts": "1",
    "no_broken_fixed_expressions": "1",
}  # fmt: skip
MATTR = "MATTR-50 All Words (excl. target words)"
MEASURE_HEADERS = [
    f"{side} {header}" for header, _, _ in exporter.MEASURE_COLUMNS for side in ("Source", "Final")
]
# Every Session 4 column the study log holds for a text.
S4 = [f"{prefix}_{name}" for prefix in ("source", "adapted") for name in MEASURES]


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


def adapt(client, fake, **overrides) -> int:
    fake.replies.extend([REWRITE] * 8)  # retries, if the rewrite misses the level
    response = client.post("/adapt", data=FORM | overrides)
    assert response.status_code == 200, response.text
    return max(row["id"] for row in client.app.state.store.adaptations())


def approve(client, event_id: int, text: str = APPROVED):
    form = {"event_id": event_id, "reviewer_id": "R01", "text": text, **TICKS}
    response = client.post("/approve", data=form, headers={"X-STAT-Request": "1"})
    assert response.status_code == 200, response.text


def add_old_row(db_path, event_id: int) -> None:
    """A copy of an adaptation as an older STAT logged it: no Session 4 columns."""
    store = StudyStore(db_path)
    record = store.get(event_id)
    store.append({k: v for k, v in record.items() if k not in ("id", *S4)})


def rows(client) -> list[dict]:
    response = client.get("/admin/export.xlsx")
    assert response.status_code == 200
    ws = load_workbook(io.BytesIO(response.content)).active
    header = [cell.value for cell in ws[1]]
    return [dict(zip(header, values)) for values in ws.iter_rows(2, values_only=True)]


def csv_rows(client, url: str) -> list[dict]:
    response = client.get(url)
    assert response.status_code == 200
    return list(csv.DictReader(io.StringIO(response.content.decode("utf-8"))))


def test_old_raw_approved_and_control_rows_all_export(client, fake, db_path):
    raw = adapt(client, fake)
    adapt(client, fake, condition_group="control")
    approved = adapt(client, fake)
    approve(client, approved)
    add_old_row(db_path, raw)

    raw_row, control, approved_row, old = rows(client)

    assert [r["Text Measured (Approved or Raw)"] for r in (raw_row, control, approved_row, old)] == [
        "Raw", "Raw", "Approved", "Raw",
    ]  # fmt: skip
    assert approved_row["Approved Text"] == APPROVED
    for header in MEASURE_HEADERS:
        for row in (raw_row, control, approved_row, old):
            assert isinstance(row[header], int | float), (header, row[header])
        # The old row is measured in memory and matches the row it was copied from.
        assert old[header] == pytest.approx(raw_row[header]), header
    for header, _, _ in exporter.MEASURE_COLUMNS:
        assert control[f"Source {header}"] == control[f"Final {header}"]  # word for word
    assert raw_row["Source Target-Word Occurrences"] == 2
    assert raw_row["Target-Word Occurrences per Keyword"] == (
        "plausible: source 1, final 1\ndog: source 1, final 1"
    )
    assert len(csv_rows(client, "/admin/export_pspp.csv")) == 4
    assert len(csv_rows(client, "/admin/export.csv")) == 5  # four adaptations, one approval
    stored = StudyStore(db_path).adaptations()[-1]  # the old row: still empty in the log
    assert all(stored[name] is None for name in S4)


def test_final_columns_measure_the_approved_text(client, fake, db_path):
    event = adapt(client, fake)
    approve(client, event)
    store = StudyStore(db_path)
    approval = store.latest_approvals()[event]

    (row,) = rows(client)

    assert row[f"Final {MATTR}"] == pytest.approx(approval["adapted_mattr50_all"])
    assert row["Final Lexical Score (of 6) (incl. target words)"] == pytest.approx(
        approval["adapted_lexical_score"]
    )
    # The approval copies the source measures, so its raw-CSV row is complete too.
    assert approval["source_mattr50_all"] == store.get(event)["source_mattr50_all"]
    assert approval["source_lexical_score"] == store.get(event)["source_lexical_score"]


def test_missing_numbers_are_blank_in_every_numeric_column(client, fake, db_path):
    adapt(client, fake)
    (record,) = StudyStore(db_path).adaptations()
    keep = {"source_text", "adapted_text", "source_text_id", "source_level", "adapted_level"}
    empty = record | {
        k: None
        for k in record
        if k.startswith(("source_", "adapted_")) and k not in keep
    } | {"original_word_count": None, "adapted_word_count": None, "word_diff_pct": None}

    ws = load_workbook(io.BytesIO(exporter.workbook([empty]))).active
    header = [cell.value for cell in ws[1]]
    row = dict(zip(header, next(ws.iter_rows(2, values_only=True))))

    numeric = [h for h, _, _, fmt in exporter.COLUMNS if fmt is not None]
    assert all(row[h] != exporter.MISSING for h in numeric)
    for column in [*MEASURE_HEADERS, "Source Words", "Source Composite Score",
                   "Source B2–C2 Content Words (%) (incl. target words)",
                   "Source Target-Word Occurrences", "Final Target-Word Occurrences"]:
        assert row[column] is None, column


def test_short_texts_leave_mattr_blank_in_every_export(client, fake, db_path):
    short = "The plausible dog was sick. The weather was bad."
    fake.replies.extend([{"adapted_text": short}] * 8)
    client.post("/adapt", data=FORM | {"source_text": short, "condition_group": "control"})

    (row,) = rows(client)
    (pspp_row,) = csv_rows(client, "/admin/export_pspp.csv")

    assert row[f"Source {MATTR}"] is None
    assert pspp_row["src_mattr"] == pspp_row["fin_mattr"] == pspp_row["src_mattrc"] == ""


def test_relabelled_distinct_word_columns_keep_their_values(client, fake, db_path):
    adapt(client, fake)
    (record,) = StudyStore(db_path).adaptations()

    (row,) = rows(client)

    assert row["Source B2–C2 Content Words (%) (incl. target words)"] == record["source_advanced_pct"]
    assert row["Adapted B2–C2 Content Words (%) (incl. target words)"] == (
        record["adapted_advanced_pct"]
    )


def test_measure_columns_form_one_expanded_outline_group(client, fake):
    adapt(client, fake)
    ws = load_workbook(io.BytesIO(client.get("/admin/export.xlsx").content)).active
    header = [cell.value for cell in ws[1]]
    first, last = (header.index(MEASURE_HEADERS[i]) + 1 for i in (0, -1))

    (group,) = [d for d in ws.column_dimensions.values() if d.outline_level == 1]

    assert last - first + 1 == len(MEASURE_HEADERS) == 18
    assert (group.min, group.max) == (first, last)
    assert not group.hidden
    assert header[first - 1 : last] == MEASURE_HEADERS
    assert get_column_letter(first) == group.index


def test_polysemy_and_mtld_stay_out_of_excel_and_mtld_goes_to_pspp_labelled(client, fake):
    adapt(client, fake)
    headers = [h.lower() for h in rows(client)[0]]
    names = csv_rows(client, "/admin/export_pspp.csv")[0].keys()

    for word in ("polysem", "sense", "mtld"):
        assert not [h for h in headers if word in h], word
    assert not [n for n in names if "polys" in n or "sense" in n]
    assert {"src_mtld", "fin_mtld"} <= names
    syntax = client.get("/admin/export_pspp.sps").text
    assert f"/src_mtld 'Source - {pspp.MTLD_LABEL}'" in syntax


def test_pspp_csv_is_plain_utf8_with_short_ascii_names_and_no_passages(client, fake):
    adapt(client, fake)

    response = client.get("/admin/export_pspp.csv")
    body = response.content

    assert response.headers["content-disposition"] == f'attachment; filename="{pspp.CSV_NAME}"'
    assert not body.startswith(b"\xef\xbb\xbf") and b"\r" not in body
    text = body.decode("utf-8")
    header, row = text.splitlines()[:2]
    assert header.split(",") == pspp.NAMES
    assert all(name.isascii() and len(name) <= 19 for name in pspp.NAMES)
    assert "researchers" not in text  # no passage text
    values = dict(zip(pspp.NAMES, row.split(",")))
    assert values["cond"] == "3" and values["approved"] == "0"
    assert "." in values["src_mattr"] and float(values["src_mattr"]) > 0


def test_pspp_syntax_reads_every_variable_and_labels_it(client):
    syntax = client.get("/admin/export_pspp.sps").text

    assert "GET DATA" in syntax and "/TYPE=TXT" in syntax and pspp.CSV_NAME in syntax
    assert "Untested" in syntax
    for name, label, fmt in pspp.VARIABLES:
        assert f"    {name} {fmt}" in syntax
        assert label.replace("'", "''") in syntax
    assert "3 'Experimental i+1'" in syntax


def test_file_ids_match_across_pspp_raw_csv_and_text_files(client, fake, db_path):
    raw = adapt(client, fake)
    approved = adapt(client, fake, condition_group="experimental_without_i_plus_1")
    approve(client, approved)
    add_old_row(db_path, raw)
    store = StudyStore(db_path)
    approval = store.latest_approvals()[approved]

    pspp_rows = {int(r["event_id"]): r for r in csv_rows(client, "/admin/export_pspp.csv")}
    log = {int(r["id"]): r for r in csv_rows(client, "/admin/export.csv")}
    archive = zipfile.ZipFile(io.BytesIO(client.get("/admin/export_texts.zip").content))
    files = {name.removesuffix(".txt"): archive.read(name) for name in archive.namelist()}

    for event, row in pspp_rows.items():
        final_event = approval["id"] if event == approved else event
        assert row["source_text_file_id"] == log[event]["source_text_file_id"]
        assert row["final_text_file_id"] == log[final_event]["final_text_file_id"]
        for name in (row["source_text_file_id"], row["final_text_file_id"]):
            assert name in files
            content = files[name]
            assert not content.startswith(b"\xef\xbb\xbf") and b"\r" not in content
            assert text_file_id(content.decode("utf-8")) == name
    old = max(pspp_rows)
    assert pspp_rows[old]["source_text_file_id"] == pspp_rows[raw]["source_text_file_id"]
    assert pspp_rows[approved]["final_text_file_id"] == text_file_id(APPROVED)


def test_text_file_ids_ignore_line_end_style():
    assert text_file_id("One.\r\nTwo.") == text_file_id("One.\nTwo.") == text_file_id("One.\rTwo.")
    assert text_file_id("One.\nTwo.").startswith("stat_") and len(text_file_id("x")) == 21


def test_new_exports_stay_on_the_host_computer(fake, db_path):
    app = create_app(profiler=get_profiler(), client=fake, db_path=db_path)
    with TestClient(app, client=("192.168.1.20", 50000)) as remote:
        for url in ("/admin/export_pspp.csv", "/admin/export_pspp.sps", "/admin/export_texts.zip"):
            assert remote.get(url).status_code == 403, url


def test_drawer_links_every_export(client):
    page = client.get("/").text

    for url in ("/admin/export_pspp.csv", "/admin/export_pspp.sps", "/admin/export_texts.zip"):
        assert f'href="{url}"' in page
    assert "ready for PSPP" not in page
