"""report_e0.py: the Stage 0 baseline figures, read from a stress results folder."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report_e0  # noqa: E402


def result(level: str, composite: float, *, warnings=(), hard=(), missing=(), parity=True,
           unfinished=False, ran_on=False) -> dict:  # fmt: skip
    """One invented results.jsonl line with the fields the report reads."""
    record = {"unfinished": unfinished, "attempts": [
        {"calls": [{"done_reason": "length" if ran_on else "stop", "ran_on": ran_on,
                    "gpu_share": 1.0}]}]}  # fmt: skip
    return {
        "warnings": list(warnings),
        "remaining_above_target_words": {word: "B1" for word in hard},
        "summary_row": {
            "target_level": "A2", "adapted_level": level,
            "adapted_composite_score": composite, "adapted_lexical_score": composite - 0.1,
            "adapted_syntactic_score": composite + 0.1, "adapted_words_per_sentence": 10.0,
            "adapted_subordinate_clauses": 0.5, "missing_keywords": json.dumps(list(missing)),
            "within_parity": parity, "attempts": 1, "generation_latency_ms": 20000,
            "attempt_records": json.dumps(record),
        },
    }  # fmt: skip


def test_report_counts_levels_warnings_and_unfinished_texts(tmp_path, capsys):
    rows = [
        result("A2", 2.0),
        result("A2+", 2.4, warnings=["Lost negation: 'not' is gone"], hard=["harbour"],
               missing=["tide"], parity=False, unfinished=True, ran_on=True),
    ]  # fmt: skip
    folder = tmp_path / "run"
    folder.mkdir()
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (folder / "results.jsonl").write_text(lines, encoding="utf-8")
    out_json = tmp_path / "e0.json"

    assert report_e0.main([str(folder), "--json", str(out_json)]) == 0

    figures = json.loads(out_json.read_text(encoding="utf-8"))[str(folder)]
    assert figures["levels_reached"] == {"A2": 1, "A2+": 1}
    assert figures["on_target"] == 1
    assert figures["composite"] == {"mean": 2.2, "median": 2.2, "min": 2.0, "max": 2.4}
    assert figures["meaning_warnings"] == {"Lost negation": 1, "Numbers changed": 0,
                                           "Lost caution": 0}  # fmt: skip
    assert figures["hard_words_left"] == {"total": 1, "texts_with_any": 1}
    assert figures["missing_keywords"] == {"total": 1, "texts_with_any": 1}
    assert figures["outside_word_limit"] == 1
    assert figures["ran_on_calls"] == 1
    assert figures["unfinished_texts"] == 1
    assert figures["model_seconds_per_text"]["mean"] == 20.0
    assert json.loads(capsys.readouterr().out) == {str(folder): figures}
