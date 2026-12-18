"""The study log as one readable Excel worksheet that statistics software can import.

Row 1 holds the only header and every later row one adaptation, with no banner or
summary rows, so SPSS, R and pandas read the sheet as it is (GNU PSPP cannot open
.xlsx files: it reads the separate CSV export, see thesis_tool.pspp). Metrics stay
numbers; only the cell format makes them readable, and a missing number is an empty
cell.
"""

import io
import json
import math
from collections.abc import Callable
from datetime import datetime

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

from thesis_tool.adapter import CONTROL, EXPERIMENTAL, EXPERIMENTAL_I_PLUS_1
from thesis_tool.fit import base_target, effective_target, target_fit
from thesis_tool.pairs import PairCheck, check_all

XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SHEET_NAME = "STAT Study Data"
MISSING = "—"  # a text field the row has no value for; missing numbers stay empty
FONT = "Calibri"
LINE_PT, PADDING_PT = 15, 12
MAX_ROW_HEIGHT = 409  # Excel's limit: a longer passage scrolls inside its cell
WIDTHS = {"metric": (14, 24), "list": (34, 42), "text": (60, 60)}

# Text and fill pairs keep at least 4.5:1 contrast (WCAG AA for 11 pt text).
NAVY, WHITE, INK = "1E3A5F", "FFFFFF", "111827"
ZEBRA = ("FFFFFF", "F4F7FA")
GRID = "D0D7DE"
GOOD = ("E6F4EA", "137333")  # 5.2:1
CAUTION = ("FEF7E0", "9A5200")  # 5.5:1; #B06000 on this fill is 4.3:1

CONDITION_LABELS = {
    CONTROL: "Control",
    EXPERIMENTAL: "Experimental without i+1",
    EXPERIMENTAL_I_PLUS_1: "Experimental i+1",
    "untargeted_adaptation": "General level rewrite (earlier version)",
    "i_plus_1_targeted": "Targeted i+1 (earlier version)",
}
FIT_TONES = {"Exact": "good", "Off": "caution"}  # Close keeps the row's own fill
PAIR_TONES = {"Pass": "good", "Fail": "caution"}  # No partner yet keeps its fill
PAIR = "pair_check"  # added to each record by workbook(); never stored
APPROVAL = "latest_approval"  # the same: the adaptation's latest approval row, if any
TREATMENTS = {"auto": "auto", "keep": "untouched", "comma": "explained in commas"}


def _loads(record: dict, name: str):
    """A JSON column, or None when the row was logged before the column existed."""
    raw = record.get(name)
    return None if raw is None else json.loads(raw)


def _yes(value: bool) -> str:
    return "Yes" if value else "No"


def _listed(values: list | None, separator: str) -> str | None:
    return None if values is None else separator.join(values) or MISSING


def _timestamp(record: dict) -> datetime:
    # Stored in UTC; Excel has no time zones, so the cell is naive UTC.
    return datetime.fromisoformat(record["session_timestamp_utc"]).replace(tzinfo=None)


def _fit(record: dict, field: str) -> str | int | None:
    fit = target_fit(record)
    return None if fit is None else getattr(fit, field)


def _pair(record: dict, field: str) -> object:
    check: PairCheck | None = record.get(PAIR)
    if check is None:
        return None
    if field in ("without", "with_"):
        text = getattr(check, field)
        return None if text is None else text.composite
    return getattr(check, field)


def _setting(value: int | None) -> str | None:
    return None if value is None else _yes(bool(value))


def _approved(record: dict, field: str) -> object:
    """A column of the latest approval; blank for a text nobody approved. Approved
    measures sit in their own columns: raw and approved texts are never pooled."""
    approval = record.get(APPROVAL)
    return None if approval is None else approval.get(field)


def _final(record: dict, field: str) -> object:
    """An "adapted_" measure of the final text: the latest approved one, else raw."""
    return (record.get(APPROVAL) or record).get(f"adapted_{field}")


def _occurrences(record: dict) -> str:
    """One line per protected keyword: its occurrences in the source and final text."""
    source = _loads(record, "source_target_counts") or {}
    raw = (record.get(APPROVAL) or record).get("adapted_target_counts")
    final = json.loads(raw) if raw else {}
    lines = [f"{k}: source {source.get(k, 0)}, final {final.get(k, 0)}" for k in source]
    return "\n".join(lines) or MISSING


# Source and Final columns of the descriptive measures, in the collapsible group:
# (header, measure, number format). Diversity measures leave the target words out.
MEASURE_COLUMNS = (
    ("MATTR-50 All Words (excl. target words)", "mattr50_all", "0.000"),
    ("MATTR-50 Content Words (excl. target words)", "mattr50_content", "0.000"),
    ("Adjacent-Sentence Content Overlap (whole text)", "adjacent_content_overlap", "0.000"),
    ("Repeated Content Words (%) (whole text)", "repeated_content_pct", '0.0"%"'),
    ("Connectives per 100 Words (whole text)", "connectives_per_100", "0.0"),
    (
        "Connectives per 100 Words without and/or (whole text)",
        "connectives_no_and_or_per_100",
        "0.0",
    ),
    ("Lexical Score (of 6) (incl. target words)", "lexical_score", "0.00"),
    ("B2–C2 Content Tokens (%) (excl. target words)", "b2_c2_token_pct", '0.0"%"'),
    ("Mean Zipf, Content Words (excl. target words)", "mean_zipf_content", "0.00"),
)


def _measure_columns() -> list[tuple[str, str, Callable[[dict], object], str]]:
    columns = []
    for header, name, fmt in MEASURE_COLUMNS:
        columns += [
            (f"Source {header}", "metric", _get(f"source_{name}"), fmt),
            (f"Final {header}", "metric", lambda r, name=name: _final(r, name), fmt),
        ]
    return columns


def _protected(record: dict) -> int:
    return len(json.loads(record["target_vocabulary_lemmas"]))


def _survived(record: dict) -> int:
    lost = json.loads(record["missing_keywords"] or "[]")
    return max(_protected(record) - len(lost), 0)


def _glosses_detected(record: dict) -> int | None:
    found = _loads(record, "detected_glosses")
    return None if found is None else len(found)


def _model(record: dict) -> str:
    if record["condition_group"] == CONTROL:
        return "No model call (control)"
    attempts = record["attempts"] or 0
    return (
        f"{record['slm_model_name']}, {attempts} attempt{'' if attempts == 1 else 's'}"
    )


def _outcome(item: dict) -> str:
    if item["treatment"] is None:  # a row logged before levels and treatments
        parts = ["level and treatment not logged"]
    else:
        parts = [item["cefr_level"] or "no CEFR level", TREATMENTS[item["treatment"]]]
    if item["meaning"]:
        parts.append(f"sense: {item['meaning']}")
    if item["glossed"]:
        parts.append(f"gloss detected: {_yes(item['gloss_detected'])}")
    return f"{item['keyword']} [{', '.join(parts)}, survived: {_yes(item['survived'])}]"


def _outcomes(record: dict) -> str:
    if (items := _loads(record, "keyword_outcomes")) is None:
        # Logged before levels and treatments were stored: survival and glosses only.
        lost = set(json.loads(record["missing_keywords"] or "[]"))
        glossed = set(json.loads(record["glossed_keywords"] or "[]"))
        found = _loads(record, "detected_glosses") or {}
        items = [
            {
                "keyword": lemma,
                "cefr_level": None,
                "treatment": None,
                "meaning": None,
                "glossed": lemma in glossed,
                "gloss_detected": lemma in found,
                "survived": lemma not in lost,
            }
            for lemma in json.loads(record["target_vocabulary_lemmas"])
        ]
    return "\n".join(map(_outcome, items)) or MISSING


def _warnings(record: dict) -> str | None:
    if (warnings := _loads(record, "warnings")) is None:
        return None
    return "\n".join(w[:1].upper() + w[1:] for w in warnings) or "No warnings"


def _repair(item: dict) -> str:
    line = f"{item['before']} → {item['after'] or 'removed'}"
    if item["count"] > 1:
        line += f" (×{item['count']})"
    if not item["applied"]:
        line += (
            " (suggested, not accepted)"
            if item["kind"] == "lost_letters"
            else " (undone)"
        )
    elif item["kind"] == "lost_letters":
        line += " (suggestion accepted)"
    return line


def _repairs(record: dict) -> str | None:
    if (items := _loads(record, "text_repairs")) is None:
        return None
    return "\n".join(map(_repair, items)) or "None"


def _get(name: str) -> Callable[[dict], object]:
    return lambda record: record.get(name)


# Header, width class, value, number format (None: general).
COLUMNS: list[tuple[str, str, Callable[[dict], object], str | None]] = [
    ("Timestamp", "metric", _timestamp, "yyyy-mm-dd hh:mm:ss"),
    ("Participant ID", "metric", _get("participant_id"), None),
    (
        "Condition Group",
        "metric",
        lambda r: CONDITION_LABELS.get(r["condition_group"], r["condition_group"]),
        None,
    ),
    ("Discipline", "metric", _get("discipline"), None),
    ("Source CEFR Level", "metric", _get("source_level"), None),
    ("Source Composite Score", "metric", _get("source_composite_score"), "0.00"),
    # Base: the level chosen in Step 2, blank when STAT used the detected level.
    # Effective: what the text was adapted to (base + one half-step for i+1).
    ("Base Target", "metric", base_target, None),
    ("Effective Target", "metric", effective_target, None),
    ("Adapted CEFR Level", "metric", _get("adapted_level"), None),
    ("Adapted Composite Score", "metric", _get("adapted_composite_score"), "0.00"),
    # Describes this one text; it does not show that the two groups differ.
    ("Target Fit", "metric", lambda r: _fit(r, "label"), None),
    ("Level Difference (half-steps)", "metric", lambda r: _fit(r, "difference"), "+0;-0;0"),
    # Latest "without i+1" text against the latest i+1 text with the same source,
    # base target, model, keywords and measurement version (thesis_tool.pairs).
    ("Pair Check", "metric", lambda r: _pair(r, "status"), None),
    ("Pair Score without i+1", "metric", lambda r: _pair(r, "without"), "0.00"),
    ("Pair Score i+1", "metric", lambda r: _pair(r, "with_"), "0.00"),
    ("Pair Composite Gap", "metric", lambda r: _pair(r, "gap"), "+0.00;-0.00;0.00"),
    ("Measurement Version", "metric", _get("measurement_version"), "0"),
    ("Source Words", "metric", _get("original_word_count"), "0"),
    ("Adapted Words", "metric", _get("adapted_word_count"), "0"),
    ("Word Count Change (%)", "metric", _get("word_diff_pct"), '0.0"%"'),
    ("Source Words per Sentence", "metric", _get("source_words_per_sentence"), "0.00"),
    (
        "Adapted Words per Sentence",
        "metric",
        _get("adapted_words_per_sentence"),
        "0.00",
    ),
    (
        "Source Subordinate Clauses per Sentence",
        "metric",
        _get("source_subordinate_clauses"),
        "0.00",
    ),
    (
        "Adapted Subordinate Clauses per Sentence",
        "metric",
        _get("adapted_subordinate_clauses"),
        "0.00",
    ),
    # Distinct content words (types), not tokens: relabelled in Session 4 so they
    # cannot be confused with the token measure in the group below.
    (
        "Source B2–C2 Content Words (%) (incl. target words)",
        "metric",
        _get("source_advanced_pct"),
        '0.0"%"',
    ),
    (
        "Adapted B2–C2 Content Words (%) (incl. target words)",
        "metric",
        _get("adapted_advanced_pct"),
        '0.0"%"',
    ),
    ("Keywords Protected (Count)", "metric", _protected, "0"),
    ("Keywords Survived (Count)", "metric", _survived, "0"),
    (
        "Comma Glosses Requested",
        "metric",
        lambda r: len(json.loads(r["glossed_keywords"] or "[]")),
        "0",
    ),
    ("Comma Glosses Detected", "metric", _glosses_detected, "0"),
    ("Model & Attempts", "metric", _model, None),
    (
        "Explain Restored Keywords Automatically",
        "metric",
        lambda r: _setting(r.get("auto_explain_restored")),
        None,
    ),
    ("Approved", "metric", lambda r: _yes(r.get(APPROVAL) is not None), None),
    ("Approved CEFR Level", "metric", lambda r: _approved(r, "adapted_level"), None),
    (
        "Approved Composite Score",
        "metric",
        lambda r: _approved(r, "adapted_composite_score"),
        "0.00",
    ),
    ("Approved Words", "metric", lambda r: _approved(r, "adapted_word_count"), "0"),
    ("Approved Text Edited", "metric", lambda r: _setting(_approved(r, "text_edited")), None),
    ("Reviewer ID", "metric", lambda r: _approved(r, "reviewer_id"), None),
    ("Latency (ms)", "metric", _get("generation_latency_ms"), "#,##0"),
    ("Protected Keywords & Outcomes", "list", _outcomes, None),
    (
        "Preserved Titles & References",
        "list",
        lambda r: _listed(_loads(r, "preserved_titles"), "; "),
        None,
    ),
    (
        "Removed B2–C2 Words",
        "list",
        lambda r: _listed(_loads(r, "removed_advanced_words"), ", "),
        None,
    ),
    (
        "Introduced B2–C2 Words",
        "list",
        lambda r: _listed(_loads(r, "introduced_advanced_words"), ", "),
        None,
    ),
    ("Warnings", "list", _warnings, None),
    ("Text Repairs", "list", _repairs, None),
    ("Source Text", "text", _get("source_text"), None),
    ("Adapted Text", "text", _get("adapted_text"), None),
    ("Approved Text", "text", lambda r: _approved(r, "adapted_text"), None),
    (
        "Text Measured (Approved or Raw)",
        "metric",
        lambda r: "Approved" if r.get(APPROVAL) else "Raw",
        None,
    ),
    *_measure_columns(),
    ("Source Target-Word Occurrences", "metric", _get("source_target_occurrences"), "0"),
    ("Final Target-Word Occurrences", "metric", lambda r: _final(r, "target_occurrences"), "0"),
    ("Target-Word Occurrences per Keyword", "list", _occurrences, None),
]
HEADERS = [header for header, *_ in COLUMNS]
# The 18 measure columns form one outline group, expanded by default.
GROUP = (
    HEADERS.index(f"Source {MEASURE_COLUMNS[0][0]}") + 1,
    HEADERS.index(f"Final {MEASURE_COLUMNS[-1][0]}") + 1,
)


def _value(get: Callable[[dict], object], record: dict, fmt: str | None) -> object:
    """A cell value; a missing number (a column with a number format) stays empty."""
    value = get(record)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None if fmt else MISSING
    if isinstance(value, str):
        # XML cannot hold control characters such as a pasted vertical tab.
        return ILLEGAL_CHARACTERS_RE.sub("", value)
    return value


def wrapped_lines(value: object, width: int) -> int:
    """Lines a cell of this many characters' width needs once its words wrap."""
    if not isinstance(value, str):
        return 1
    lines = 0
    for paragraph in value.split("\n"):
        lines += 1
        used = 0
        for word in paragraph.split():
            if used and used + 1 + len(word) > width:
                lines += 1
                used = 0
            used += (1 if used else 0) + len(word)
            while used > width:  # a word longer than the cell breaks across lines
                lines += 1
                used -= width
    return lines


def _width(kind: str, header: str, values: list[object]) -> int:
    low, high = WIDTHS[kind]
    longest = max(
        [
            max(map(len, header.split())),
            math.ceil(len(header) / 2),  # a header may wrap onto a second line
            *(
                max(map(len, str(v).split("\n")))
                for v in values
                if v is not None and not isinstance(v, datetime)
            ),
            *(19 for v in values if isinstance(v, datetime)),
        ]
    )
    return min(max(longest + 2, low), high)


def attach(records: list[dict], approvals: dict[int, dict]) -> list[dict]:
    """Adaptation records with their pair check and latest approval (never stored)."""
    return [
        r | {PAIR: check, APPROVAL: approvals.get(r["id"])}
        for r, check in zip(records, check_all(records, approvals))
    ]


def workbook(records: list[dict], approvals: dict[int, dict] | None = None) -> bytes:
    """Adaptation records, oldest first, as an .xlsx file; `approvals` maps an
    adaptation id to its latest approval."""
    approvals = approvals or {}
    book = Workbook()
    ws = book.active
    ws.title = SHEET_NAME
    book.properties.title = "STAT — Smart Text Adaptation Tool: Study Export"
    book.properties.creator = "STAT"

    side = Side(style="thin", color=GRID)
    border = Border(left=side, right=side, top=side, bottom=side)
    body_font = Font(name=FONT, size=11, color=INK)
    zebra = [PatternFill("solid", fgColor=colour) for colour in ZEBRA]
    status = {
        "good": (
            PatternFill("solid", fgColor=GOOD[0]),
            Font(name=FONT, size=11, color=GOOD[1]),
        ),
        "caution": (
            PatternFill("solid", fgColor=CAUTION[0]),
            Font(name=FONT, size=11, color=CAUTION[1]),
        ),
    }
    passage = Alignment(wrap_text=True, vertical="top")
    metric = Alignment(wrap_text=True, vertical="center")

    records = attach(records, approvals)
    rows = [[_value(get, record, fmt) for _, _, get, fmt in COLUMNS] for record in records]
    widths = [
        _width(kind, header, [row[i] for row in rows])
        for i, (header, kind, _, _) in enumerate(COLUMNS)
    ]

    ws.append(HEADERS)
    for cell in ws[1]:
        cell.font = Font(name=FONT, size=11, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = metric
        cell.border = border
    ws.row_dimensions[1].height = (
        max(wrapped_lines(h, w) for h, w in zip(HEADERS, widths)) * LINE_PT + PADDING_PT
    )

    for number, values in enumerate(rows, 2):
        for column, (value, (header, kind, _, fmt)) in enumerate(
            zip(values, COLUMNS), 1
        ):
            cell = ws.cell(number, column, value)
            if isinstance(value, str) and value.startswith("="):
                cell.data_type = "s"  # text, never a formula
            cell.font = body_font
            cell.fill = zebra[number % 2]
            cell.border = border
            cell.alignment = metric if kind == "metric" else passage
            if fmt and not isinstance(value, str):
                cell.number_format = fmt
            tone = None
            if header == "Target Fit" and value in FIT_TONES:
                tone = FIT_TONES[value]
            elif header == "Pair Check" and value in PAIR_TONES:
                tone = PAIR_TONES[value]
            elif header == "Warnings" and value not in (MISSING, "No warnings"):
                tone = "caution"
            if tone:
                cell.fill, cell.font = status[tone]
        lines = max(wrapped_lines(v, w) for v, w in zip(values, widths))
        ws.row_dimensions[number].height = min(
            lines * LINE_PT + PADDING_PT, MAX_ROW_HEIGHT
        )

    for column, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(column)].width = width
    first, last = map(get_column_letter, GROUP)
    ws.column_dimensions.group(first, last, outline_level=1, hidden=False)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{ws.max_row}"
    ws.sheet_view.showGridLines = True
    ws.print_options.gridLines = True
    ws.print_title_rows = "1:1"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)

    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()
