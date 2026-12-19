"""Rehaul Stage 0, Part F: the E0 baseline figures for one or more result folders.

Read-only. For each folder (one condition of run_stress.py) prints: levels reached
and the number on target, the composite, lexical and syntactic scores (mean,
median, range), words and clauses per sentence, hard words left, missing keywords,
meaning warnings (lost negation, changed numbers, lost caution), texts outside the
word-count limit, model time per text, and any reply that ran on or text that a
time limit left unfinished. With --json it writes the same figures to a new file.

    uv run python scripts/report_e0.py benchmarks/results/rehaul_e0_no_i1 \\
        benchmarks/results/rehaul_e0_i1
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

MEANING = ("Lost negation", "Numbers changed", "Lost caution")


def load(folder: Path) -> list[dict]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def spread(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {"mean": round(statistics.mean(values), 2),
            "median": round(statistics.median(values), 2),
            "min": round(min(values), 2), "max": round(max(values), 2)}  # fmt: skip


def figures(rows: list[dict]) -> dict:
    summary = [r["summary_row"] for r in rows]
    records = [json.loads(s["attempt_records"]) if s.get("attempt_records") else {}
               for s in summary]  # fmt: skip
    calls = [c for rec in records for a in rec.get("attempts", []) for c in a.get("calls", [])]
    targets = Counter(s["target_level"] for s in summary)
    return {
        "texts": len(rows),
        "target": dict(targets),
        "levels_reached": dict(sorted(Counter(s["adapted_level"] for s in summary).items())),
        "on_target": sum(s["adapted_level"] == s["target_level"] for s in summary),
        "composite": spread([s["adapted_composite_score"] for s in summary]),
        "lexical": spread([s["adapted_lexical_score"] for s in summary]),
        "syntactic": spread([s["adapted_syntactic_score"] for s in summary]),
        "words_per_sentence": spread([s["adapted_words_per_sentence"] for s in summary]),
        "clauses_per_sentence": spread([s["adapted_subordinate_clauses"] for s in summary]),
        "hard_words_left": {
            "total": sum(len(r["remaining_above_target_words"]) for r in rows),
            "texts_with_any": sum(bool(r["remaining_above_target_words"]) for r in rows),
        },
        "missing_keywords": {
            "total": sum(len(json.loads(s["missing_keywords"])) for s in summary),
            "texts_with_any": sum(bool(json.loads(s["missing_keywords"])) for s in summary),
        },
        "meaning_warnings": {
            kind: sum(any(w.startswith(kind) for w in r["warnings"]) for r in rows)
            for kind in MEANING
        },
        "outside_word_limit": sum(not s["within_parity"] for s in summary),
        "attempts": dict(sorted(Counter(s["attempts"] for s in summary).items())),
        "model_seconds_per_text": spread([s["generation_latency_ms"] / 1000 for s in summary]),
        "model_calls": len(calls),
        "ran_on_calls": sum(bool(c.get("ran_on")) for c in calls),
        "timed_out_calls": sum(bool(c.get("timed_out")) for c in calls),
        "unfinished_texts": sum(bool(rec.get("unfinished")) for rec in records),
        "done_reasons": dict(Counter(c.get("done_reason") for c in calls)),
        "gpu_shares": sorted({c.get("gpu_share") for c in calls}, key=str),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--json", type=Path, help="also write the figures to this new file")
    args = parser.parse_args(argv)
    report = {str(folder): figures(load(folder)) for folder in args.folders}
    print(json.dumps(report, indent=2))
    if args.json:
        with args.json.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
