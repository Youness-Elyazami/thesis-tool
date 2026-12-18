"""Session 4b: compare a "before" and an "after" 15-passage run of one condition.

Read-only. Prints, for each folder, the figures Part G of the Session 4b brief asks
for: levels reached and the number on target, composite mean, median and range, A2
texts in the upper half of the A2 band (composite 2.00-2.24) and texts at or above
the A2/A2+ cut-off (2.25), words per sentence, the share of sentences under 8 words,
clauses per sentence, hard words left, missing keywords, meaning warnings and the
word-count limit; then a summary of the per-attempt log and the prompt lengths. With
--sample N it also prints N passages (chosen with seed 42) side by side.

    uv run python scripts/compare_s4b.py benchmarks/results/s4b_before_15_no_i1 \\
        benchmarks/results/s4b_check_15_no_i1 --sample 5
"""

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from thesis_tool.profiler import GRANULAR_LEVELS, get_profiler

A2_UPPER, CUT = 2.0, 2.25  # A2 is 1.75-2.24 on the composite; A2+ starts at 2.25
SHORT = 8  # a sentence under this many words counts as short
MEANING = ("Lost negation", "Numbers changed", "Lost caution")
# Score entries in ranking order. Before Session 4b there was no level fit and
# choppiness was part of "undershoot"; the entries that rows do not record (the echo
# and the word gap) are left out, so a tie on them shows as "later entries".
ORDER_BEFORE = (
    "leak", "copy", "near_copy", "missing", "negation_losses", "numbers_losses",
    "caution_losses", "hard_words", "long", "sense", "gloss", "gloss_shape",
    "dictionary", "negation", "cefr", "undershoot", "parity", "breaks",
)  # fmt: skip
ORDER_AFTER = (
    "leak", "copy", "near_copy", "missing", "negation_losses", "numbers_losses",
    "caution_losses", "hard_words", "level_fit", "long", "undershoot", "choppy",
    "sense", "gloss", "gloss_shape", "dictionary", "negation", "cefr", "parity", "breaks",
)  # fmt: skip


def load(folder: Path) -> list[dict]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def words_in(sentence) -> int:
    return sum(1 for t in sentence if not (t.is_punct or t.is_space))


def figures(profiler, rows: list[dict]) -> dict:
    composites = [r["after_profile"]["composite_score"] for r in rows]
    levels = Counter(r["adaptation"]["adapted_level"] for r in rows)
    on_target = sum(r["adaptation"]["adapted_level"] == r["adaptation"]["target_level"] for r in rows)
    sentences = [s for r in rows for s in profiler.parse(r["adapted_text"]).sents if s.text.strip()]
    short = sum(words_in(s) < SHORT for s in sentences)
    a2 = [c for r, c in zip(rows, composites) if r["adaptation"]["adapted_level"] == "A2"]
    return {
        "levels": dict(sorted(levels.items(), key=lambda kv: GRANULAR_LEVELS.index(kv[0]))),
        "on_target": on_target,
        "composite_mean": round(statistics.fmean(composites), 3),
        "composite_median": round(statistics.median(composites), 3),
        "composite_range": (min(composites), max(composites)),
        "a2_texts": len(a2),
        "a2_upper_half": sum(c >= A2_UPPER for c in a2),
        "at_or_above_2.25": sum(c >= CUT for c in composites),
        "words_per_sentence": round(statistics.fmean(
            r["after_profile"]["syntactic"]["mean_sentence_length"] for r in rows), 2),  # fmt: skip
        "sentences_under_8_words_pct": round(100 * short / len(sentences), 1),
        "clauses_per_sentence": round(statistics.fmean(
            r["after_profile"]["syntactic"]["clauses_per_sentence"] for r in rows), 2),  # fmt: skip
        "hard_words_left": sum(len(r["remaining_above_target_words"]) for r in rows),
        "missing_keywords": sum(len(r["adaptation"]["missing_keywords"]) for r in rows),
        "texts_with_meaning_warnings": sum(
            any(w.startswith(MEANING) for w in r["warnings"]) for r in rows),  # fmt: skip
        "meaning_warnings": sum(w.startswith(MEANING) for r in rows for w in r["warnings"]),
        "outside_word_count_limit": sum(not r["adaptation"]["within_parity"] for r in rows),
    }


def entries(row: dict, target: str) -> dict:
    failed = set(row["failed_checks"])
    level = row["block_level"]
    over = max(0, GRANULAR_LEVELS.index(level) - GRANULAR_LEVELS.index(target)) if level else 0
    values = {name: name not in failed for name in ORDER_AFTER}
    values |= {
        "missing": -row["missing_keywords"], "hard_words": -row["hard_words"],
        "level_fit": -over,
        **{k: -row[k] for k in ("negation_losses", "numbers_losses", "caution_losses")},
    }  # fmt: skip
    return values


def decider(winner: dict, others: list[dict], target: str, order) -> str:
    """The first score entry on which the winner beats the best of the others."""
    best = entries(winner, target)
    rivals = [entries(o, target) for o in others]
    runner = max(rivals, key=lambda v: tuple(v[name] for name in order))
    for name in order:
        if best[name] != runner[name]:
            return name
    return "later entries (echo or word gap) or a tie"


def attempt_summary(rows: list[dict], after: bool) -> dict:
    order = ORDER_AFTER if after else ORDER_BEFORE
    blocks: dict[tuple, list] = {}
    for r in rows:
        for a in r.get("attempts", []):
            blocks.setdefault((r["id"], a["block"]), []).append((r, a))
    attempts, winners, failed, deciders = Counter(), Counter(), Counter(), Counter()
    choppy_retries = 0
    for items in blocks.values():
        attempts[len(items)] += 1
        target = items[0][0]["adaptation"]["target_level"]
        rows_ = [a for _, a in items]
        won = next(a for a in rows_ if a["won"])
        winners[won["attempt"]] += 1
        for a in rows_:
            failed.update(a["failed_checks"])
        last = max(a["attempt"] for a in rows_)
        model_attempts = [a for a in rows_ if a["attempt"] < last]
        choppy_retries += sum("choppy" in a["failed_checks"] for a in model_attempts)
        if len(rows_) > 1:
            deciders[decider(won, [a for a in rows_ if a is not won], target, order)] += 1
    return {
        "blocks": len(blocks),
        "attempts_per_block": dict(sorted(attempts.items())),
        "winning_attempt": dict(sorted(winners.items())),
        "failed_checks_over_all_attempts": dict(failed.most_common()),
        "attempts_whose_choppiness_was_followed_by_a_retry": choppy_retries,
        "deciding_entry_when_several_attempts": dict(deciders.most_common()),
    }


def prompt_lengths(rows: list[dict]) -> dict | None:
    prompts = [p for r in rows for p in r.get("prompts", []) if p["kind"] == "rewrite"]
    if not prompts:
        return None
    firsts = [p for p in prompts if not p["retry"]]
    retries = [p for p in prompts if p["retry"]]

    def stats(values):
        return {"n": len(values), "mean": round(statistics.fmean(values), 1),
                "min": min(values), "max": max(values)} if values else None  # fmt: skip

    return {
        "first_prompt_words": stats([p["words"] for p in firsts]),
        "first_prompt_chars": stats([p["chars"] for p in firsts]),
        "retry_message_words": stats([p["retry_words"] for p in retries]),
        "retry_message_chars": stats([p["retry_chars"] for p in retries]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args(argv)
    profiler = get_profiler()
    runs = {"before": load(args.before), "after": load(args.after)}
    report = {
        name: {
            "folder": str(folder),
            "texts": len(rows),
            **figures(profiler, rows),
            "attempts": attempt_summary(rows, after=name == "after"),
            "prompt_lengths": prompt_lengths(rows),
        }
        for (name, rows), folder in zip(runs.items(), (args.before, args.after))
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.sample:
        before = {r["id"]: r for r in runs["before"]}
        after = {r["id"]: r for r in runs["after"]}
        ids = sorted(before.keys() & after.keys())
        for pid in sorted(random.Random(42).sample(ids, min(args.sample, len(ids)))):
            print(f"\n===== {pid} =====")
            print(f"SOURCE ({before[pid]['adaptation']['source_level']}):\n{before[pid]['source_text']}\n")
            for name, run in (("BEFORE", before), ("AFTER", after)):
                r = run[pid]
                print(f"{name} ({r['adaptation']['adapted_level']}, composite "
                      f"{r['after_profile']['composite_score']}):\n{r['adapted_text']}\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
