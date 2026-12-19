"""Append-only study log: SQLite (WAL) with a flat CSV export."""

import csv
import hashlib
import io
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from thesis_tool.descriptive import MEASURES, column_type

COLUMNS = {
    "event_type": "TEXT NOT NULL",  # "adaptation", "approval" or "reading"
    "ref_event_id": "INTEGER",  # approval or reading -> its adaptation
    "participant_id": "TEXT NOT NULL",
    "condition_group": "TEXT NOT NULL",
    "session_timestamp_utc": "TEXT NOT NULL",
    "source_text_id": "TEXT NOT NULL",
    "adapted_text": "TEXT NOT NULL",
    "target_vocabulary_lemmas": "TEXT NOT NULL",  # JSON list
    "reading_duration_ms": "INTEGER",
    "interaction_count": "INTEGER",
    "slm_model_name": "TEXT NOT NULL",
    "generation_latency_ms": "INTEGER NOT NULL",
    "source_text": "TEXT NOT NULL",
    "source_level": "TEXT",
    "selected_level": "TEXT",
    "i_plus_1": "INTEGER",
    "target_level": "TEXT",
    "adapted_level": "TEXT",
    "original_word_count": "INTEGER",
    "adapted_word_count": "INTEGER",
    "word_diff_pct": "REAL",
    "within_parity": "INTEGER",
    "glossed_keywords": "TEXT",  # JSON list: glosses requested from the model
    "comma_glossed_items": "TEXT",  # JSON list: items that passed the necessity gate
    "missing_keywords": "TEXT",  # JSON list
    "attempts": "INTEGER",
    # Validation sub-metrics; empty in rows logged before they were added.
    "source_lexical_score": "REAL",
    "adapted_lexical_score": "REAL",
    "source_syntactic_score": "REAL",
    "adapted_syntactic_score": "REAL",
    "source_words_per_sentence": "REAL",
    "adapted_words_per_sentence": "REAL",
    "source_subordinate_clauses": "REAL",  # per sentence
    "adapted_subordinate_clauses": "REAL",  # per sentence
    "adapted_connective_density": "REAL",
    "ngsl_coverage_pct": "REAL",  # of the adapted text
    "nawl_coverage_pct": "REAL",  # of the adapted text
    # Vocabulary depth (WordNet WSD): % of content words that are polysemous.
    "source_polysemy_score": "REAL",
    "adapted_polysemy_score": "REAL",
    "secondary_sense_keyword_count": "INTEGER",  # protected keywords, source sense
    # Formulaic language (WordNet idioms, compounds, phrasal verbs): count and density.
    "source_mwe_count": "INTEGER",
    "adapted_mwe_count": "INTEGER",
    "adapted_mwe_density": "REAL",  # per 100 words of the adapted text
    # For the Excel export; empty in older rows, which it measures again.
    "discipline": "TEXT",  # the researcher's discipline label, as confirmed
    "source_composite_score": "REAL",  # 1.0 (A1) to 6.0 (C2)
    "adapted_composite_score": "REAL",
    "source_advanced_pct": "REAL",  # % of distinct content words at B2-C2
    "adapted_advanced_pct": "REAL",
    "removed_advanced_words": "TEXT",  # JSON list: B2-C2 lemmas the adaptation lost
    "introduced_advanced_words": "TEXT",  # JSON list: B2-C2 lemmas it added
    "detected_glosses": "TEXT",  # JSON object: keyword lemma -> inline gloss
    "preserved_titles": "TEXT",  # JSON list: titles the prompt kept verbatim
    "keyword_outcomes": "TEXT",  # JSON list: level, treatment, gloss, survival
    "warnings": "TEXT",  # JSON list: the warnings shown with the result
    # Step 1 clean-up (Session 2): JSON list of the repairs listed for the source,
    # each with "applied"; empty in rows logged before it existed.
    "text_repairs": "TEXT",
    # profiler.MEASUREMENT_VERSION that scored the row; empty before Session 2.
    "measurement_version": "INTEGER",
    # Session 3. "Explain restored keywords automatically": 1 or 0; empty for control
    # and for rows logged before it existed.
    "auto_explain_restored": "INTEGER",
    # Approval rows: who approved, the four ticks (JSON) and whether the approved
    # text differs from the generated one. Its adapted_* columns measure it again.
    "reviewer_id": "TEXT",
    "review_checklist": "TEXT",
    "text_edited": "INTEGER",
    # Reading rows: "approved" or "raw", and the id of the row whose text was shown.
    "shown_version": "TEXT",
    "shown_event_id": "INTEGER",
    # Rehaul Stage 0: JSON object with every model attempt of an adaptation (text,
    # failed checks, ranking entries, whether it won, each call's timings). In the
    # raw CSV only, never in the Excel sheet or the PSPP file; empty for control,
    # approval and reading rows and for rows logged before it existed.
    "attempt_records": "TEXT",
    # Session 4: descriptive measures (thesis_tool.descriptive) of the source and of
    # the adapted text (in an approval row, the approved text). Empty in older rows,
    # which every export measures in memory without writing to them.
    **{
        f"{prefix}_{name}": column_type(name)
        for prefix in ("source", "adapted")
        for name in MEASURES
    },
}
HEADER = ["id", *COLUMNS]
# Worked out at export, never stored: the .txt names of the passages a row measures.
FILE_ID_COLUMNS = ["source_text_file_id", "final_text_file_id"]
HISTORY_COLUMNS = (
    "id, session_timestamp_utc, participant_id, condition_group, source_level, "
    "adapted_level, original_word_count, adapted_word_count, slm_model_name, "
    "substr(source_text, 1, 120) AS excerpt"
)


def text_file_id(text: str) -> str:
    """The file name, without ".txt", of a passage whenever STAT exports one: "stat_"
    and the first 16 hex digits of the SHA-256 of its UTF-8 text with LF line ends.
    The same text always gets the same name, so TAALES or TAALED output joins the
    exports row by row, old rows included."""
    return "stat_" + hashlib.sha256(lf_text(text).encode("utf-8")).hexdigest()[:16]


def lf_text(text: str) -> str:
    """A passage as it is written to its .txt file: LF line ends only."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _safe_cell(value: object) -> object:
    """Stop spreadsheets from running text cells as formulas."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


class StudyStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS events "
                f"(id INTEGER PRIMARY KEY AUTOINCREMENT, {columns})"
            )
            # A log from an earlier version gains new columns; its rows are untouched.
            existing = {row["name"] for row in db.execute("PRAGMA table_info(events)")}
            for name, kind in COLUMNS.items():
                if name not in existing:
                    db.execute(f"ALTER TABLE events ADD COLUMN {name} {kind}")
            for action in ("UPDATE", "DELETE"):
                db.execute(
                    f"CREATE TRIGGER IF NOT EXISTS events_no_{action.lower()} "
                    f"BEFORE {action} ON events BEGIN "
                    "SELECT RAISE(ABORT, 'events is append-only'); END"
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")  # flush every commit to disk
            db.row_factory = sqlite3.Row
            with db:
                yield db
        finally:
            db.close()

    def append(self, record: dict) -> int:
        if unknown := record.keys() - COLUMNS.keys():
            raise ValueError(f"unknown columns: {sorted(unknown)}")
        names = ", ".join(record)
        marks = ", ".join("?" for _ in record)
        with self._connect() as db:
            cursor = db.execute(
                f"INSERT INTO events ({names}) VALUES ({marks})", list(record.values())
            )
            return cursor.lastrowid

    def get(self, event_id: int) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return dict(row) if row else None

    def history(self) -> list[dict]:
        """Summaries of every adaptation, newest first."""
        query = (
            f"SELECT {HISTORY_COLUMNS} FROM events "
            "WHERE event_type = 'adaptation' ORDER BY id DESC"
        )
        with self._connect() as db:
            return [dict(row) for row in db.execute(query)]

    def latest_model(self) -> str | None:
        """The model of the most recent adaptation that used one; control uses none."""
        query = (
            "SELECT slm_model_name FROM events WHERE event_type = 'adaptation' "
            "AND slm_model_name NOT IN ('', 'none') ORDER BY id DESC LIMIT 1"
        )
        with self._connect() as db:
            row = db.execute(query).fetchone()
        return row["slm_model_name"] if row else None

    def adaptations(self) -> list[dict]:
        """Every adaptation in full, oldest first; reading events are left out."""
        query = "SELECT * FROM events WHERE event_type = 'adaptation' ORDER BY id"
        with self._connect() as db:
            return [dict(row) for row in db.execute(query)]

    def approvals(self, event_id: int) -> list[dict]:
        """Every approval of one adaptation, oldest first; the last one counts."""
        query = (
            "SELECT * FROM events WHERE event_type = 'approval' AND ref_event_id = ? "
            "ORDER BY id"
        )
        with self._connect() as db:
            return [dict(row) for row in db.execute(query, (event_id,))]

    def latest_approvals(self) -> dict[int, dict]:
        """Adaptation id -> its latest approval, for every approved adaptation."""
        query = "SELECT * FROM events WHERE event_type = 'approval' ORDER BY id"
        with self._connect() as db:
            return {row["ref_event_id"]: dict(row) for row in db.execute(query)}

    def events(self) -> list[dict]:
        """Every event in full, oldest first."""
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM events ORDER BY id")]

    def export_csv(self, rows: list[dict] | None = None) -> str:
        """Every event (or the given rows) as CSV, with the two text file IDs: the
        source and the text whose adapted_* columns the row measures (generated,
        approved or shown)."""
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(HEADER + FILE_ID_COLUMNS)
        for row in self.events() if rows is None else rows:
            texts = (row.get("source_text"), row.get("adapted_text"))
            ids = [text_file_id(text) if text is not None else "" for text in texts]
            writer.writerow([*(_safe_cell(row.get(name)) for name in HEADER), *ids])
        return buffer.getvalue()
