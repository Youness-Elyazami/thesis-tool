"""The descriptive measures as a plain CSV for GNU PSPP, with a syntax file to read it.

PSPP's GET DATA reads text, Gnumeric and ODS files but not .xlsx, so this file, not
the Excel sheet, is the PSPP route. One row per adaptation; short ASCII variable
names; decimal points; an empty field for a missing value; no passages (the two file
IDs name the .txt files of the texts each row measures). UTF-8 without a byte-order
mark, LF line ends.

The syntax file has not been run in PSPP: PSPP was not installed when it was written.
"""

import csv
import io

from thesis_tool.adapter import CONTROL, EXPERIMENTAL, EXPERIMENTAL_I_PLUS_1
from thesis_tool.storage import text_file_id

CSV_NAME = "STAT_pspp.csv"
SPS_NAME = "STAT_pspp.sps"
MTLD_LABEL = "MTLD - unstable under 300 words, not a thesis result"

CONDITION_CODES = {
    CONTROL: (1, "Control"),
    EXPERIMENTAL: (2, "Experimental without i+1"),
    EXPERIMENTAL_I_PLUS_1: (3, "Experimental i+1"),
    "untargeted_adaptation": (4, "General level rewrite (earlier version)"),
    "i_plus_1_targeted": (5, "Targeted i+1 (earlier version)"),
}

# (short name, study-log measure without its prefix, label, PSPP format). Each gives
# a "src_" variable (the source) and a "fin_" variable (the final text: the latest
# approved text, else the raw generated text).
MEASURES = (
    ("comp", "composite_score", "CEFR composite score (of 6), whole text", "F6.2"),
    ("lex", "lexical_score", "Lexical score (of 6), whole text incl. target words", "F6.2"),
    (
        "b2c2tok",
        "b2_c2_token_pct",
        "B2-C2 content tokens (%), excl. target words",
        "F7.2",
    ),
    ("zipf", "mean_zipf_content", "Mean Zipf, content words, excl. target words", "F6.3"),
    ("mattr", "mattr50_all", "MATTR-50 all words, excl. target words", "F7.4"),
    ("mattrc", "mattr50_content", "MATTR-50 content words, excl. target words", "F7.4"),
    ("overlap", "adjacent_content_overlap", "Adjacent-sentence content overlap, whole text", "F7.4"),
    ("reppct", "repeated_content_pct", "Repeated content words (%), whole text", "F7.2"),
    ("conn", "connectives_per_100", "Connectives per 100 words, whole text", "F7.2"),
    (
        "connx",
        "connectives_no_and_or_per_100",
        "Connectives per 100 words without and/or, whole text",
        "F7.2",
    ),
    ("tocc", "target_occurrences", "Target-word occurrences", "F5.0"),
    ("mtld", "mtld", MTLD_LABEL, "F8.2"),
)
LEADING = (
    ("event_id", "Adaptation event id in the study log", "F8.0"),
    ("part_id", "Participant ID", "A64"),
    ("cond", "Condition group", "F1.0"),
    ("approved", "Final text is the approved text (1) or the raw text (0)", "F1.0"),
)
TRAILING = (
    ("source_text_file_id", "File name (.txt) of the source text", "A21"),
    ("final_text_file_id", "File name (.txt) of the final text", "A21"),
)
VARIABLES = (
    *LEADING,
    *(
        (f"{side}_{short}", f"{name} - {label}", fmt)
        for short, _, label, fmt in MEASURES
        for side, name in (("src", "Source"), ("fin", "Final"))
    ),
    *TRAILING,
)
NAMES = [name for name, *_ in VARIABLES]


def _number(value: object) -> str:
    return "" if value is None else repr(float(value)) if isinstance(value, float) else str(value)


def _row(record: dict, approval: dict | None) -> list[str]:
    final = approval or record
    values: dict[str, object] = {
        "event_id": record["id"],
        "part_id": record["participant_id"] or "",
        "cond": CONDITION_CODES.get(record["condition_group"], (None,))[0],
        "approved": int(approval is not None),
        "source_text_file_id": text_file_id(record["source_text"]),
        "final_text_file_id": text_file_id(final["adapted_text"]),
    }
    for short, name, _, _ in MEASURES:
        values[f"src_{short}"] = record.get(f"source_{name}")
        values[f"fin_{short}"] = final.get(f"adapted_{name}")
    return [_number(values[name]) for name in NAMES]


def data_csv(records: list[dict], approvals: dict[int, dict]) -> str:
    """One row per adaptation, measures already completed for older rows."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(NAMES)
    for record in records:
        writer.writerow(_row(record, approvals.get(record["id"])))
    return buffer.getvalue()


def _quoted(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def syntax() -> str:
    """PSPP syntax that reads the CSV (saved next to it) and labels every variable."""
    variables = "\n".join(f"    {name} {fmt}" for name, _, fmt in VARIABLES)
    labels = "\n".join(f"  /{name} {_quoted(label)}" for name, label, _ in VARIABLES)
    values = "\n".join(f"  {code} {_quoted(label)}" for code, label in CONDITION_CODES.values())
    return f"""* STAT descriptive measures for GNU PSPP.
* Save this file and {CSV_NAME} in the same folder, then run it there.
* Untested: written without a PSPP installation to run it.
* Missing values are empty fields and read as system-missing.

GET DATA
  /TYPE=TXT
  /FILE={_quoted(CSV_NAME)}
  /ENCODING='UTF-8'
  /ARRANGEMENT=DELIMITED
  /DELCASE=LINE
  /FIRSTCASE=2
  /DELIMITERS=","
  /QUALIFIER='"'
  /VARIABLES=
{variables}.

VARIABLE LABELS
{labels[3:]}.

VALUE LABELS cond
{values}
  /approved 0 'Raw text' 1 'Approved text'.

EXECUTE.
"""
