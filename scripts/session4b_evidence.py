"""Evidence for the Session 4b methodology entries. Read-only: nothing is written.

Prints the figures quoted in docs/methodology_rationale.md (Session 4b) and
docs/limitations.md:

1. testphase4 (records 8 and 9 of data/study_records.db, opened read-only): words per
   sentence and composite of the generated and the approved text.
2. The synonym hint STAT offered for "hire" at A2 (only while `synonym_hints` exists,
   that is, at or before the Session 4b commit that removed it).
3. Lost-negation losses on the 100 saved pairs of 7 December 2026 (stress_v13_100),
   and how many rest on "not only / just / merely" alone.
4. Possible added endings on the same 100 pairs (once `added_ending` exists).
5. The rating and tagging errors of testphase4 ("unrealistically", "needs").

    uv run python scripts/session4b_evidence.py
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

from thesis_tool import meaning_checks
from thesis_tool.profiler import get_profiler

PROJECT = Path(__file__).resolve().parents[1]
DB = PROJECT / "data" / "study_records.db"
PAIRS = PROJECT / "benchmarks" / "results" / "stress_v13_100" / "results.jsonl"
NOT_ONLY = re.compile(r"(?i)\bnot\s+(?:only|just|merely)\b")


def records(*ids: int) -> dict[int, dict]:
    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    marks = ",".join("?" for _ in ids)
    rows = db.execute(f"SELECT * FROM events WHERE id IN ({marks})", ids).fetchall()
    db.close()
    return {row["id"]: dict(row) for row in rows}


def sentences(profiler, text: str) -> list:
    return [s for s in profiler.parse(text).sents if s.text.strip()]


def main() -> int:
    profiler = get_profiler()
    print("1. testphase4")
    rows = records(8, 9)
    for number, row in sorted(rows.items()):
        measured = profiler.diagnose(row["adapted_text"])
        short = [s for s in sentences(profiler, row["adapted_text"]) if len(
            [t for t in s if not (t.is_punct or t.is_space)]) < 8]  # fmt: skip
        print(
            f"   record {number} ({row['event_type']}): "
            f"{measured.syntactic.mean_sentence_length} words per sentence, composite "
            f"{measured.composite_score}, level {measured.overall_level}, "
            f"{len(short)} sentences under 8 words"
        )
    print("\n2. Synonym hint for 'hire' at A2")
    if hasattr(profiler, "synonym_hints"):
        source = rows[8]["source_text"]
        paragraph = next(p for p in source.split("\n\n") if "hires" in p)
        print(f"   {profiler.synonym_hints(paragraph, ['hire'], 'A2')}")
    else:
        print("   synonym_hints no longer exists (removed in Session 4b).")

    print("\n3. Lost negations on stress_v13_100")
    pairs = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines()]
    losses, texts, not_only = 0, 0, []
    endings = []
    for pair in pairs:
        source = sentences(profiler, pair["source_text"])
        adapted = sentences(profiler, pair["adapted_text"])
        found = meaning_checks.lost_negations(source, adapted)
        losses += len(found)
        texts += bool(found)
        not_only += [(pair["id"], loss.source) for loss in found if NOT_ONLY.search(loss.source)]
        if hasattr(meaning_checks, "added_ending") and (
            ending := meaning_checks.added_ending(source, adapted)
        ):
            endings.append((pair["id"], ending))
    print(f"   {losses} lost-negation losses in {texts} of {len(pairs)} texts")
    print(f"   {len(not_only)} of them have 'not only / just / merely' in the source sentence:")
    for pid, sentence in not_only:
        print(f"     {pid}: {sentence}")

    print("\n4. Possible added endings on stress_v13_100")
    if hasattr(meaning_checks, "added_ending"):
        print(f"   {len(endings)} of {len(pairs)} texts")
        for pid, sentence in endings:
            print(f"     {pid}: {sentence}")
    else:
        print("   added_ending does not exist yet.")

    print("\n5. Rating and tagging (testphase4)")
    for word, pos in (("unrealistically", "ADV"), ("unrealistic", "ADJ"),
                      ("need", "NOUN"), ("need", "VERB")):  # fmt: skip
        level, zipf, inferred = profiler.lookup(word, pos)
        print(f"   {word} ({pos}): {level.name}, Zipf {zipf:.2f}, inferred {inferred}")
    for text in ("Poverty needs help more than new shirts.",
                 "Many think money should go to help end hunger because poverty needs "
                 "help more than new shirts."):  # fmt: skip
        tags = [(t.text, t.pos_, t.tag_, t.lemma_) for t in profiler.parse(text) if t.lower_ == "needs"]
        print(f"   {text!r}: {tags}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
