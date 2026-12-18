"""The Excel study export: one readable worksheet that statistics software can import."""

import io
import json
import re
from datetime import date, datetime

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from fakes import FakeOllama
from thesis_tool import exporter
from thesis_tool.app import create_app
from thesis_tool.profiler import get_profiler
from thesis_tool.storage import StudyStore

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SOURCE = (
    "The meticulous researchers decided to abandon the plausible plan because "
    "their dog was sick and the weather was very bad."
)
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
    "discipline": "Applied Linguistics",
}
HEADERS = [
    "Timestamp", "Participant ID", "Condition Group", "Discipline",
    "Source CEFR Level", "Source Composite Score", "Base Target", "Effective Target",
    "Adapted CEFR Level", "Adapted Composite Score", "Target Fit",
    "Level Difference (half-steps)", "Pair Check", "Pair Score without i+1",
    "Pair Score i+1", "Pair Composite Gap", "Measurement Version",
    "Source Words", "Adapted Words", "Word Count Change (%)",
    "Source Words per Sentence", "Adapted Words per Sentence",
    "Source Subordinate Clauses per Sentence",
    "Adapted Subordinate Clauses per Sentence",
    "Source B2–C2 Content Words (%) (incl. target words)",
    "Adapted B2–C2 Content Words (%) (incl. target words)",
    "Keywords Protected (Count)", "Keywords Survived (Count)",
    "Comma Glosses Requested", "Comma Glosses Detected", "Model & Attempts",
    "Explain Restored Keywords Automatically", "Approved", "Approved CEFR Level",
    "Approved Composite Score", "Approved Words", "Approved Text Edited", "Reviewer ID",
    "Latency (ms)", "Protected Keywords & Outcomes", "Preserved Titles & References",
    "Removed B2–C2 Words", "Introduced B2–C2 Words", "Warnings", "Text Repairs",
    "Source Text", "Adapted Text", "Approved Text", "Text Measured (Approved or Raw)",
    "Source MATTR-50 All Words (excl. target words)",
    "Final MATTR-50 All Words (excl. target words)",
    "Source MATTR-50 Content Words (excl. target words)",
    "Final MATTR-50 Content Words (excl. target words)",
    "Source Adjacent-Sentence Content Overlap (whole text)",
    "Final Adjacent-Sentence Content Overlap (whole text)",
    "Source Repeated Content Words (%) (whole text)",
    "Final Repeated Content Words (%) (whole text)",
    "Source Connectives per 100 Words (whole text)",
    "Final Connectives per 100 Words (whole text)",
    "Source Connectives per 100 Words without and/or (whole text)",
    "Final Connectives per 100 Words without and/or (whole text)",
    "Source Lexical Score (of 6) (incl. target words)",
    "Final Lexical Score (of 6) (incl. target words)",
    "Source B2–C2 Content Tokens (%) (excl. target words)",
    "Final B2–C2 Content Tokens (%) (excl. target words)",
    "Source Mean Zipf, Content Words (excl. target words)",
    "Final Mean Zipf, Content Words (excl. target words)",
    "Source Target-Word Occurrences", "Final Target-Word Occurrences",
    "Target-Word Occurrences per Keyword",
]  # fmt: skip
MEASURE_HEADERS = HEADERS[HEADERS.index("Text Measured (Approved or Raw)") + 1 : -3]
NUMERIC = [
    "Source Composite Score", "Adapted Composite Score", "Source Words",
    "Adapted Words", "Word Count Change (%)", "Source Words per Sentence",
    "Adapted Words per Sentence", "Source Subordinate Clauses per Sentence",
    "Adapted Subordinate Clauses per Sentence",
    "Source B2–C2 Content Words (%) (incl. target words)",
    "Adapted B2–C2 Content Words (%) (incl. target words)", "Keywords Protected (Count)",
    "Keywords Survived (Count)", "Comma Glosses Requested", "Comma Glosses Detected",
    "Latency (ms)",
]  # fmt: skip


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


def adapt(client, fake, **overrides):
    fake.replies.append(overrides.pop("reply", REWRITE))
    response = client.post("/adapt", data=FORM | overrides)
    assert response.status_code == 200, response.text
    return response


def sheet(client):
    response = client.get("/admin/export.xlsx")
    assert response.status_code == 200
    return load_workbook(io.BytesIO(response.content)).active


def rows(ws) -> list[dict]:
    header = [cell.value for cell in ws[1]]
    return [dict(zip(header, values)) for values in ws.iter_rows(2, values_only=True)]


def cells(ws, column: str):
    index = [cell.value for cell in ws[1]].index(column) + 1
    return [ws.cell(row, index) for row in range(2, ws.max_row + 1)]


def test_endpoint_returns_a_dated_xlsx_download(client, fake):
    adapt(client, fake)

    response = client.get("/admin/export.xlsx")

    assert response.status_code == 200
    assert response.headers["content-type"] == XLSX
    name = f"STAT_study_export_{date.today():%Y-%m-%d}.xlsx"
    assert response.headers["content-disposition"] == f'attachment; filename="{name}"'
    assert load_workbook(io.BytesIO(response.content))  # opens cleanly


def test_workbook_has_one_sheet_with_plain_english_headers_in_row_1(client, fake):
    adapt(client, fake)

    response = client.get("/admin/export.xlsx")
    book = load_workbook(io.BytesIO(response.content))

    assert book.sheetnames == ["STAT Study Data"]
    ws = book.active
    assert [cell.value for cell in ws[1]] == HEADERS
    assert not ws.merged_cells.ranges
    assert ws.max_row == 2  # no title banner above, no summary rows below
    assert all(not re.search(r"[a-z]_[a-z]", header) for header in HEADERS)


def test_header_row_is_white_bold_on_slate_navy(client, fake):
    adapt(client, fake)

    for cell in sheet(client)[1]:
        assert cell.font.b and cell.font.sz == 11
        assert cell.font.color.rgb.endswith("FFFFFF")
        assert cell.fill.fgColor.rgb.endswith("1E3A5F")
        assert cell.font.name in ("Calibri", "Arial")


def test_metrics_are_stored_as_numbers(client, fake):
    adapt(client, fake)

    (row,) = rows(sheet(client))

    for column in NUMERIC:
        assert isinstance(row[column], int | float), (column, row[column])
    assert isinstance(row["Timestamp"], datetime)
    assert row["Source Words"] == 20
    assert row["Keywords Protected (Count)"] == 2
    assert row["Keywords Survived (Count)"] == 2
    assert 1.0 <= row["Source Composite Score"] <= 6.0
    assert row["Word Count Change (%)"] == pytest.approx(
        (row["Adapted Words"] - 20) / 20 * 100, abs=0.01
    )


def test_full_texts_are_kept_wrapped_and_only_missing_numbers_are_blank(client, fake):
    adapt(client, fake)
    adapt(client, fake, condition_group="control", discipline="")

    ws = sheet(client)
    first, control = rows(ws)

    assert first["Source Text"] == SOURCE
    assert first["Adapted Text"] == REWRITE["adapted_text"]
    assert control["Adapted Text"] == SOURCE
    for cell in cells(ws, "Source Text") + cells(ws, "Adapted Text"):
        assert cell.alignment.wrap_text and cell.alignment.vertical == "top"
    for cell in cells(ws, "Participant ID") + cells(ws, "Source Words"):
        assert cell.alignment.vertical == "center"
    numeric = {h for h, _, _, fmt in exporter.COLUMNS if fmt is not None}
    for row in (first, control):
        for column, value in row.items():
            if column in numeric:  # Session 4: a missing number is an empty cell
                assert value is None or isinstance(value, int | float | datetime), column
                continue
            assert value is not None, column
            assert str(value).strip().lower() not in ("none", "nan", "null", ""), column
    # A 20-word text is too short for a 50-word MATTR window: blank, never a dash.
    assert first["Source MATTR-50 All Words (excl. target words)"] is None
    assert control["Discipline"] == "—"
    assert first["Discipline"] == "Applied Linguistics"


def test_readable_columns_use_yes_no_and_plain_lists(client, fake):
    adapt(client, fake)

    (row,) = rows(sheet(client))

    assert row["Condition Group"] == "Experimental i+1"
    assert row["Target Fit"] in ("Exact", "Close", "Off")
    outcomes = row["Protected Keywords & Outcomes"].splitlines()
    assert len(outcomes) == 2
    assert re.fullmatch(r"plausible \[[^\]]+, survived: Yes\]", outcomes[0])
    assert re.fullmatch(r"dog \[[^\]]+, survived: Yes\]", outcomes[1])
    assert row["Preserved Titles & References"] == "—"
    assert row["Model & Attempts"].startswith("qwen3.5:4b, ")
    assert "attempt" in row["Model & Attempts"]


def test_preserved_titles_are_listed(client, fake):
    source = (
        "In the novel The Old Man and the Sea, a meticulous fisherman decides to "
        "abandon his plausible plan because the weather was very bad."
    )
    reply = {
        "adapted_text": "In the novel The Old Man and the Sea, a careful fisherman "
        "chooses to stop his plausible plan because the weather was truly awful."
    }
    titles = ["The Old Man and the Sea"]
    adapt(
        client, fake, reply=reply, source_text=source,
        preserved_titles=json.dumps(titles), protected_keywords="plausible",
    )  # fmt: skip

    (row,) = rows(sheet(client))

    assert row["Preserved Titles & References"] == "The Old Man and the Sea"
    assert row["Source Text"] == source


def test_status_colours_keep_wcag_aa_contrast():
    def luminance(hex_colour):
        channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    pairs = [(exporter.WHITE, exporter.NAVY), exporter.GOOD, exporter.CAUTION]
    pairs += [(exporter.INK, fill) for fill in exporter.ZEBRA]
    for first, second in pairs:
        light, dark = sorted(map(luminance, (first, second)), reverse=True)
        assert (light + 0.05) / (dark + 0.05) >= 4.5, (first, second)


def test_status_cells_pair_text_with_colour(client, fake, db_path):
    adapt(client, fake, condition_group="control")
    adapt(client, fake)
    control, record = StudyStore(db_path).adaptations()
    exact = record | {"target_level": "B1", "adapted_level": "B1"}
    close = record | {"target_level": "B1", "adapted_level": "B1+"}
    off = record | {"target_level": "B1", "adapted_level": "A2"}

    ws = load_workbook(io.BytesIO(exporter.workbook([control, exact, close, off]))).active
    fits = cells(ws, "Target Fit")
    (warning, *_) = cells(ws, "Warnings")

    assert [c.value for c in fits] == ["—", "Exact", "Close", "Off"]
    assert [r["Level Difference (half-steps)"] for r in rows(ws)] == [None, 0, 1, -2]
    assert fits[1].fill.fgColor.rgb.endswith("E6F4EA")
    assert fits[1].font.color.rgb.endswith("137333")
    assert fits[3].fill.fgColor.rgb.endswith("FEF7E0")
    assert fits[3].font.color.rgb.endswith(exporter.CAUTION[1])
    assert fits[2].fill.fgColor.rgb[-6:] in exporter.ZEBRA  # Close: no status colour
    assert warning.value.startswith("Control condition:")
    assert warning.fill.fgColor.rgb.endswith("FEF7E0")
    assert warning.font.color.rgb.endswith(exporter.CAUTION[1])


def test_base_target_is_blank_for_the_detected_level_and_both_blank_for_control(
    client, fake
):
    fake.replies.extend([REWRITE] * 8)  # retries, if the rewrite misses the level
    adapt(client, fake, condition_group="control")
    adapt(client, fake, target_level="")
    adapt(client, fake)

    control, detected, chosen = rows(sheet(client))

    assert control["Base Target"] == control["Effective Target"] == "—"
    assert detected["Base Target"] == "—"
    assert detected["Effective Target"] != "—"
    assert (chosen["Base Target"], chosen["Effective Target"]) == ("B1", "B1+")


def test_sheet_is_frozen_filtered_and_set_up_for_landscape_printing(client, fake):
    adapt(client, fake)

    ws = sheet(client)

    assert ws.freeze_panes == "C2"
    assert ws.auto_filter.ref == f"A1:{get_column_letter(len(HEADERS))}2"
    assert ws.sheet_view.showGridLines
    assert ws.page_setup.orientation == "landscape"
    assert ws.page_setup.fitToWidth == 1 and ws.page_setup.fitToHeight == 0
    assert ws.sheet_properties.pageSetUpPr.fitToPage
    widths = {cell.value: ws.column_dimensions[cell.column_letter].width for cell in ws[1]}
    assert widths["Source Text"] == widths["Adapted Text"] == 60
    assert 34 <= widths["Protected Keywords & Outcomes"] <= 42
    assert all(14 <= widths[name] <= 24 for name in NUMERIC + ["Participant ID"])


def test_row_height_follows_the_longest_wrapped_cell(client, fake):
    long_source = "\n\n".join([SOURCE] * 3)
    reply = {"adapted_text": "\n\n".join([REWRITE["adapted_text"]] * 3)}
    fake.replies.extend([reply] * 3)  # three blocks may be adapted one by one
    client.post("/adapt", data=FORM | {"source_text": long_source})

    ws = sheet(client)
    (source,) = cells(ws, "Source Text")
    lines = exporter.wrapped_lines(source.value, 60)

    assert lines >= 5
    assert ws.row_dimensions[2].height == min(lines * 15 + 12, exporter.MAX_ROW_HEIGHT)


def test_only_adaptations_become_rows(client, fake):
    response = adapt(client, fake)
    event = int(re.search(r'data-event-id="(\d+)"', response.text).group(1))
    client.post(
        "/reading",
        data={"event_id": event, "reading_duration_ms": 900, "interaction_count": 2},
    )

    assert len(rows(sheet(client))) == 1


def test_empty_log_exports_the_header_row_only(client):
    ws = sheet(client)

    assert [cell.value for cell in ws[1]] == HEADERS
    assert ws.max_row == 1


def test_rows_logged_before_the_export_columns_are_measured_again(client, fake, db_path):
    adapt(client, fake)
    (record,) = StudyStore(db_path).adaptations()
    added = (
        "discipline", "source_composite_score", "adapted_composite_score",
        "source_advanced_pct", "adapted_advanced_pct", "removed_advanced_words",
        "introduced_advanced_words", "detected_glosses", "preserved_titles",
        "keyword_outcomes", "warnings",
    )  # fmt: skip
    old = {k: v for k, v in record.items() if k not in ("id", *added)}
    StudyStore(db_path).append(old)

    new, earlier = rows(sheet(client))

    for column in NUMERIC:
        assert earlier[column] == pytest.approx(new[column]), column
    assert earlier["Removed B2–C2 Words"] == new["Removed B2–C2 Words"]
    assert earlier["Discipline"] == earlier["Warnings"] == "—"
    assert earlier["Protected Keywords & Outcomes"].splitlines() == [
        "plausible [level and treatment not logged, survived: Yes]",
        "dog [level and treatment not logged, survived: Yes]",
    ]


def test_text_cells_are_never_run_as_formulas_and_control_characters_go(
    client, fake, db_path
):
    adapt(client, fake)
    (record,) = StudyStore(db_path).adaptations()
    record["source_text"] = "=HYPERLINK(\"http://x\",\"y\")\x0b and more"
    record["adapted_text"] = "+cmd|' /C calc'!A0"

    ws = load_workbook(io.BytesIO(exporter.workbook([record]))).active
    (row,) = rows(ws)

    assert row["Source Text"] == '=HYPERLINK("http://x","y") and more'
    assert row["Adapted Text"] == "+cmd|' /C calc'!A0"
    for cell in ws[2]:
        assert cell.data_type != "f"


def test_toolbar_offers_the_excel_export(client):
    page = client.get("/").text

    assert 'href="/admin/export.xlsx"' in page
    assert "Export Excel (.xlsx)" in page
    assert ">Export CSV<" not in page


def test_excel_export_stays_on_the_host_computer(client, fake):
    adapt(client, fake)
    remote = TestClient(client.app, client=("192.168.1.20", 50000))

    assert remote.get("/admin/export.xlsx").status_code == 403


def test_text_repairs_are_listed_with_what_the_researcher_decided(client, fake):
    repairs = [
        {"kind": "ligature", "before": "ﬁrst", "after": "first", "count": 2,
         "applied": True},
        {"kind": "symbol", "before": "in¯uence", "after": "influence", "count": 1,
         "applied": False},
        {"kind": "lost_letters", "before": "dierences", "after": "differences",
         "count": 1, "applied": False},
        {"kind": "invisible", "before": "U+00AD SOFT HYPHEN", "after": "", "count": 1,
         "applied": True},
    ]
    adapt(client, fake, text_repairs=json.dumps(repairs))
    adapt(client, fake, text_repairs="[]")
    adapt(client, fake)  # a row logged before repairs were listed

    listed, none, missing = (row["Text Repairs"] for row in rows(sheet(client)))

    assert listed.splitlines() == [
        "ﬁrst → first (×2)",
        "in¯uence → influence (undone)",
        "dierences → differences (suggested, not accepted)",
        "U+00AD SOFT HYPHEN → removed",
    ]
    assert none == "None"
    assert missing == "—"


def test_pair_check_columns_compare_each_text_with_its_latest_partner(client, fake, db_path):
    adapt(client, fake, condition_group="control")
    adapt(client, fake, condition_group="experimental_without_i_plus_1")
    adapt(client, fake)
    control, without, with_ = StudyStore(db_path).adaptations()
    without |= {"adapted_level": "A2+", "adapted_composite_score": 2.70}
    with_ |= {"adapted_level": "B1", "adapted_composite_score": 2.98}
    lonely = with_ | {"id": 99, "source_text_id": "other"}
    old = with_ | {"id": 100, "measurement_version": None}

    ws = load_workbook(io.BytesIO(exporter.workbook([control, without, with_, lonely, old]))).active
    found = [
        (r["Pair Check"], r["Pair Score without i+1"], r["Pair Score i+1"],
         r["Pair Composite Gap"], r["Measurement Version"])
        for r in rows(ws)
    ]  # fmt: skip

    assert found == [
        ("—", None, None, None, 2),
        ("Pass", 2.70, 2.98, 0.28, 2),
        ("Pass", 2.70, 2.98, 0.28, 2),
        ("No partner yet", None, 2.98, None, 2),
        ("—", None, None, None, None),
    ]
    fills = [c.fill.fgColor.rgb[-6:] for c in cells(ws, "Pair Check")]
    assert fills[1] == exporter.GOOD[0]


def test_approved_measures_have_their_own_columns_and_feed_the_pair_check(client, fake, db_path):
    adapt(client, fake, condition_group="experimental_without_i_plus_1")
    adapt(client, fake)
    without, with_ = StudyStore(db_path).adaptations()
    without |= {"adapted_level": "A2+", "adapted_composite_score": 2.70}
    with_ |= {"adapted_level": "A2+", "adapted_composite_score": 2.75}
    approval = {
        "id": 50, "ref_event_id": with_["id"], "adapted_level": "B1",
        "adapted_composite_score": 2.98, "adapted_word_count": 19, "text_edited": 1,
        "reviewer_id": "R01",
    }

    ws = load_workbook(
        io.BytesIO(exporter.workbook([without, with_], {with_["id"]: approval}))
    ).active
    first, second = rows(ws)

    assert (first["Approved"], first["Approved CEFR Level"], first["Reviewer ID"]) == ("No", "—", "—")
    assert (second["Approved"], second["Approved CEFR Level"]) == ("Yes", "B1")
    assert (second["Approved Composite Score"], second["Approved Words"]) == (2.98, 19)
    assert (second["Approved Text Edited"], second["Reviewer ID"]) == ("Yes", "R01")
    assert second["Adapted CEFR Level"] == "A2+"  # the raw text keeps its own column
    assert (second["Pair Check"], second["Pair Score i+1"]) == ("Pass", 2.98)
    assert first["Explain Restored Keywords Automatically"] == "No"
