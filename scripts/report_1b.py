"""Rehaul Stage 1b, Part E: the measures and the gates, for easier and harder sources.

Read-only. Measures every text again from its wording with STAT's profiler
(MEASUREMENT_VERSION 2): the base, the A2 and A2+ versions of the two-step
pipeline, and E0's texts without i+1 (target A2) and with i+1 (target A2+) on
the same passages. The gates were fixed before the runs; for each group of 6
passages all three must hold:

    1. at least 4 A2 texts with a composite between 1.75 and 2.25, and at least
       4 A2+ texts between 2.25 and 2.75
    2. at least 4 pairs pass the pair rule
    3. no target word missing from any final text, and over the 12 final texts of
       the group no more than 2 KEEP words and 2 names or numbers missing

    uv run python scripts/report_1b.py --passages benchmarks/data/rehaul_1b_passages.json \\
        --base B --a2 A --a2plus P --e0-easy NO_I1 I1 --e0-hard NO_I1 I1 --out-dir NEW
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import compare_versions as cv

from thesis_tool.adapter import within_parity, word_count
from thesis_tool.meaning_checks import LOSS_KINDS
from thesis_tool.pairs import PairText, pair_check, wilson_interval
from thesis_tool.two_step import found_words, names_numbers_lost

GROUPS = ("easier", "harder")
CONTENT = {"NOUN", "VERB", "ADJ", "ADV"}
A2_BAND, A2_PLUS_BAND = (1.75, 2.25), (2.25, 2.75)
MIN_IN_BAND = MIN_PAIRS = 4
MAX_KEEP_MISSING = MAX_NAMES_NUMBERS_MISSING = 2


def rows(folder: Path, text_field: str) -> dict[str, str]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    found = [json.loads(line) for line in lines if line.strip()]
    return {row["id"]: row[text_field] for row in found}


def content_lemmas(text: str) -> list[str]:
    profiler, _ = cv.tools()
    return [t.lemma_.lower() for t in profiler.tokens(text) if t.pos_ in CONTENT]


def target_count(text: str, words: list[str]) -> int:
    profiler, _ = cv.tools()
    tokens = profiler.tokens(text)
    return sum(len(profiler.occurrences(w, tokens)) for w in words)


def measure(text: str, passage: dict, target: str, base: str | None = None) -> dict:
    """Every Part E measure of one text against its source."""
    profiler, adapter = cv.tools()
    source, targets, keep = (passage[k] for k in ("source_text", "target_keywords", "keep_words"))
    d = profiler.diagnose(text)
    without_keep = profiler.diagnose(profiler.without_keywords(text, keep))
    hard = profiler.words_above(text, target, targets, source)
    losses = adapter.losses(source, text)
    lemmas = content_lemmas(text)
    in_base = None
    if base is not None and lemmas:
        known = set(content_lemmas(base))
        in_base = round(sum(lemma in known for lemma in lemmas) / len(lemmas), 3)
    return {
        "level": d.overall_level,
        "composite": d.composite_score,
        "lexical": d.lexical_score,
        "syntactic": d.syntactic_score,
        "composite_without_keep": without_keep.composite_score,
        "lexical_without_keep": without_keep.lexical_score,
        "words_per_sentence": round(d.syntactic.mean_sentence_length, 2),
        "longest_sentence": max(
            (word_count(s.text) for s in adapter._sentences(text)), default=0
        ),
        "clauses_per_sentence": round(d.syntactic.clauses_per_sentence, 2),
        "words": word_count(text),
        "within_word_limit": within_parity(word_count(source), word_count(text)),
        "hard_words": len(hard),
        "hard_keep_words": len(found_words(profiler, " ".join(hard), keep)),
        "missing_targets": [w for w in targets if not found_words(profiler, text, [w])],
        "missing_keep": [w for w in keep if not found_words(profiler, text, [w])],
        "names_numbers_lost": names_numbers_lost(profiler, source, text),
        "meaning_warnings": {k: sum(loss.kind == k for loss in losses) for k in LOSS_KINDS},
        "vague_new": cv.vague_new(source, text),
        "content_words_in_base": in_base,
        "target_occurrences": target_count(text, targets),
    }


def mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def summary(texts: list[dict]) -> dict:
    return {
        "texts": len(texts),
        "levels": {lv: sum(t["level"] == lv for t in texts)
                   for lv in sorted({t["level"] for t in texts})},  # fmt: skip
        **{k: mean([t[k] for t in texts]) for k in (
            "composite", "lexical", "syntactic", "composite_without_keep",
            "lexical_without_keep", "words_per_sentence", "clauses_per_sentence",
            "content_words_in_base",
        )},  # fmt: skip
        "longest_sentence_max": max(t["longest_sentence"] for t in texts),
        "outside_word_limit": sum(not t["within_word_limit"] for t in texts),
        "hard_words": sum(t["hard_words"] for t in texts),
        "missing_targets": sum(len(t["missing_targets"]) for t in texts),
        "missing_keep": sum(len(t["missing_keep"]) for t in texts),
        "names_numbers_lost": sum(len(t["names_numbers_lost"]) for t in texts),
        "meaning_warnings": sum(sum(t["meaning_warnings"].values()) for t in texts),
        "vague_new": sum(t["vague_new"] for t in texts),
        "target_occurrences": sum(t["target_occurrences"] for t in texts),
    }


def pairs(a2: dict[str, dict], plus: dict[str, dict]) -> dict:
    checks = {
        pid: pair_check(PairText(a2[pid]["level"], a2[pid]["composite"]),
                        PairText(plus[pid]["level"], plus[pid]["composite"]))
        for pid in a2
    }  # fmt: skip
    passed = sum(c.status == "Pass" for c in checks.values())
    low, high = wilson_interval(passed, len(checks))
    return {
        "passed": passed, "of": len(checks),
        "wilson_95": [round(low, 3), round(high, 3)],
        "by_passage": {pid: {"status": c.status, "level_steps": c.level_steps,
                             "gap": c.gap, "lexical_gap": round(
                                 plus[pid]["lexical"] - a2[pid]["lexical"], 3)}
                       for pid, c in checks.items()},
        "lexical_gap_mean": mean([plus[p]["lexical"] - a2[p]["lexical"] for p in checks]),
        "composite_gap_mean": mean([plus[p]["composite"] - a2[p]["composite"] for p in checks]),
    }  # fmt: skip


def gates(a2: dict[str, dict], plus: dict[str, dict], paired: dict) -> dict:
    finals = [*a2.values(), *plus.values()]
    in_a2 = sum(A2_BAND[0] <= t["composite"] <= A2_BAND[1] for t in a2.values())
    in_plus = sum(A2_PLUS_BAND[0] <= t["composite"] <= A2_PLUS_BAND[1] for t in plus.values())
    targets = sum(len(t["missing_targets"]) for t in finals)
    keep = sum(len(t["missing_keep"]) for t in finals)
    names = sum(len(t["names_numbers_lost"]) for t in finals)
    one = in_a2 >= MIN_IN_BAND and in_plus >= MIN_IN_BAND
    two = paired["passed"] >= MIN_PAIRS
    three = targets == 0 and keep <= MAX_KEEP_MISSING and names <= MAX_NAMES_NUMBERS_MISSING
    return {
        "1_bands": {"A2_in_1.75-2.25": in_a2, "A2+_in_2.25-2.75": in_plus, "pass": one},
        "2_pairs": {"passed": paired["passed"], "pass": two},
        "3_content": {"missing_targets": targets, "missing_keep": keep,
                      "names_numbers_lost": names, "pass": three},
        "all_pass": one and two and three,
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--a2plus", type=Path, required=True)
    parser.add_argument("--e0-easy", type=Path, nargs=2, required=True, metavar=("NO_I1", "I1"))
    parser.add_argument("--e0-hard", type=Path, nargs=2, required=True, metavar=("NO_I1", "I1"))
    parser.add_argument("--out-dir", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    corpus = json.loads(args.passages.read_text(encoding="utf-8"))["passages"]
    base, a2, plus = (rows(f, "text") for f in (args.base, args.a2, args.a2plus))
    e0 = {"easier": [rows(f, "adapted_text") for f in args.e0_easy],
          "harder": [rows(f, "adapted_text") for f in args.e0_hard]}  # fmt: skip
    report: dict = {}
    for group in GROUPS:
        chosen = [p for p in corpus if p["group"] == group]
        texts: dict[str, dict] = {"source": {}, "base": {}, "A2": {}, "A2+": {},
                                  "E0 A2": {}, "E0 A2+": {}}  # fmt: skip
        for p in chosen:
            pid = p["id"]
            texts["source"][pid] = {"target_occurrences": target_count(p["source_text"],
                                                                         p["target_keywords"])}
            texts["base"][pid] = measure(base[pid], p, "A2")
            texts["A2"][pid] = measure(a2[pid], p, "A2", base[pid])
            texts["A2+"][pid] = measure(plus[pid], p, "A2+", base[pid])
            texts["E0 A2"][pid] = measure(e0[group][0][pid], p, "A2")
            texts["E0 A2+"][pid] = measure(e0[group][1][pid], p, "A2+")
            print(f"{group} {pid} measured", flush=True)
        report[group] = {
            "passages": [p["id"] for p in chosen],
            "source_target_occurrences": sum(t["target_occurrences"]
                                             for t in texts["source"].values()),
            "summary": {k: summary(list(v.values())) for k, v in texts.items() if k != "source"},
            "pairs": {"two_step": pairs(texts["A2"], texts["A2+"]),
                      "E0": pairs(texts["E0 A2"], texts["E0 A2+"])},
            "texts": texts,
        }  # fmt: skip
        report[group]["gates"] = {
            "two_step": gates(texts["A2"], texts["A2+"], report[group]["pairs"]["two_step"]),
            "E0": gates(texts["E0 A2"], texts["E0 A2+"], report[group]["pairs"]["E0"]),
        }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (args.out_dir / "report.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    lines = []
    for group in GROUPS:
        g = report[group]
        lines.append(f"=== {group} sources ({', '.join(g['passages'])}); target words in "
                     f"the sources: {g['source_target_occurrences']}")  # fmt: skip
        for name, s in g["summary"].items():
            lines.append(f"  {name}: {json.dumps(s, ensure_ascii=False)}")
        for name, p in g["pairs"].items():
            lines.append(f"  pairs {name}: {p['passed']} of {p['of']} (95% Wilson "
                         f"{p['wilson_95'][0]:.1%} to {p['wilson_95'][1]:.1%}); lexical gap "
                         f"mean {p['lexical_gap_mean']}, composite gap mean "
                         f"{p['composite_gap_mean']}")  # fmt: skip
        for name, gate in g["gates"].items():
            lines.append(f"  gates {name}: {json.dumps(gate)}")
    text = "\n".join(lines) + "\n"
    with (args.out_dir / "report.txt").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
