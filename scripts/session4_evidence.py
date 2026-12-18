"""Evidence for the Session 4 methodology entries, from two saved benchmark runs.

Read-only: measures the stored source and adapted texts again with the current
descriptive measures and prints the figures quoted in docs/methodology_rationale.md
(Section 9, S4-3 onwards). Nothing is written.

    uv run python scripts/session4_evidence.py benchmarks/results/stress_v13_100 \\
        benchmarks/results/stress_v13_100_targetB1
"""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

from wordfreq import zipf_frequency

from thesis_tool.descriptive import (
    MATTR_WINDOW,
    _key,
    _words,
    adjacent_overlap,
    describe,
    is_content_incl_names,
    keyword_counts,
    kept_lemmas,
)
from thesis_tool.profiler import get_profiler


def load(folder: Path) -> list[dict]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def mean(values) -> float:
    values = [v for v in values if v is not None]
    return statistics.fmean(values)


def ttr(lemmas: list[str]) -> float:
    return len(set(lemmas)) / len(lemmas)


def masked_mattr(profiler, text: str, keywords: list[str]) -> float | None:
    """MATTR over windows of the whole text, target words masked (not counted) inside
    each window, instead of deleted before the windows are laid."""
    sentences, hidden = _words(profiler, text, keywords)
    words = [t for s in sentences for t in s]
    if len(words) < MATTR_WINDOW:
        return None
    ratios = []
    for start in range(len(words) - MATTR_WINDOW + 1):
        kept = [t.lemma_.lower() for t in words[start : start + MATTR_WINDOW] if _key(t) not in hidden]
        if kept:
            ratios.append(len(set(kept)) / len(kept))
    return round(statistics.fmean(ratios), 4)


def zipf_with_names(profiler, text: str, keywords: list[str]) -> float | None:
    """Mean Zipf as in `describe`, but names (PROPN) that wordfreq lists also count."""
    sentences, hidden = _words(profiler, text, keywords)
    words = [t for s in sentences for t in s if _key(t) not in hidden]
    rated = {_key(t) for t in profiler.rated_words(words)}
    chosen = [t for t in words if _key(t) in rated or (t.pos_ == "PROPN" and t.is_alpha)]
    listed = [z for z in (zipf_frequency(t.lower_, "en") for t in chosen) if z > 0]
    return statistics.fmean(listed) if listed else None


def shuffled_overlap(profiler, text: str, rng: random.Random) -> float | None:
    sentences, _ = _words(profiler, text, [])
    sets = [{t.lemma_.lower() for t in s if is_content_incl_names(t)} for s in sentences]
    rng.shuffle(sets)
    return adjacent_overlap(sets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="results folder (base A2)")
    parser.add_argument("other", type=Path, help="a second run of the same passages")
    args = parser.parse_args(argv)
    profiler = get_profiler()
    rows, other = load(args.run), {r["id"]: r for r in load(args.other)}
    measured = {"source": [], "adapted": []}
    for row in rows:
        for side in measured:
            text = row[f"{side}_text"]
            keys = row["target_keywords"]
            measured[side].append(describe(profiler, text, keys) | {
                "ttr": ttr(kept_lemmas(profiler, text, keys)),
                "words": len(kept_lemmas(profiler, text, [])),
                "masked": masked_mattr(profiler, text, keys),
                "zipf_names": zipf_with_names(profiler, text, keys),
            })  # fmt: skip
    src, ada = measured["source"], measured["adapted"]
    print(f"{args.run.name}: {len(rows)} passages")
    for name in ("words", "ttr", "mattr50_all", "mattr50_content", "mtld", "mtld_full",
                 "adjacent_content_overlap", "repeated_content_pct"):  # fmt: skip
        print(f"  mean {name}: source {mean(m[name] for m in src):.3f} -> adapted "
              f"{mean(m[name] for m in ada):.3f}")  # fmt: skip
    print(f"  adapted B2-C2 content tokens: with targets {mean(m['b2_c2_token_pct_full'] for m in ada):.2f}%"
          f", without {mean(m['b2_c2_token_pct'] for m in ada):.2f}%")  # fmt: skip
    deleted = [m["mattr50_all"] for m in src + ada]
    masked = [m["masked"] for m in src + ada]
    pairs = [(d, k) for d, k in zip(deleted, masked) if d is not None and k is not None]
    r = statistics.correlation(*zip(*pairs))
    largest = max(abs(d - k) for d, k in pairs)
    print(f"  MATTR-50 deleted vs masked targets: r = {r:.4f}, largest difference {largest:.4f}, n = {len(pairs)}")
    for side, values in (("source", src), ("adapted", ada)):
        shift = [m["zipf_names"] - m["mean_zipf_content"] for m in values
                 if m["zipf_names"] is not None and m["mean_zipf_content"] is not None]  # fmt: skip
        print(f"  mean Zipf, names included minus left out ({side}): mean {statistics.fmean(shift):+.3f}"
              f", largest {max(shift, key=abs):+.3f}")  # fmt: skip
    rng = random.Random(42)
    for side, values in (("source", src), ("adapted", ada)):
        shuffled = [shuffled_overlap(profiler, row[f"{side}_text"], rng) for row in rows]
        print(f"  adjacent overlap, {side} texts: in order "
              f"{mean(m['adjacent_content_overlap'] for m in values):.3f}, sentences shuffled "
              f"(seed 42) {mean(shuffled):.3f}")  # fmt: skip
    depth = [(row["adaptation"]["validation_metrics"]["source_polysemy_score"],
              row["adaptation"]["validation_metrics"]["adapted_polysemy_score"]) for row in rows]  # fmt: skip
    rising = sum(a > s for s, a in depth if s is not None and a is not None)
    print(f"  polysemy % as stored: source {mean(s for s, _ in depth):.1f} -> adapted "
          f"{mean(a for _, a in depth):.1f}; rose in {rising} of {len(depth)} texts")
    poly = [a - s for s, a in depth]
    zipf = [a["mean_zipf_content_full"] - s["mean_zipf_content_full"] for s, a in zip(src, ada)]
    print(f"  r(polysemy change, mean Zipf change, targets included) = {statistics.correlation(poly, zipf):.2f}")
    differ = total = 0
    for row in rows:
        if row["id"] not in other:
            continue
        first = keyword_counts(profiler, row["adapted_text"], row["target_keywords"])
        second = keyword_counts(profiler, other[row["id"]]["adapted_text"], row["target_keywords"])
        total += len(first)
        differ += sum(first[k] != second[k] for k in first)
    print(f"  keyword counts that differ between {args.run.name} and {args.other.name}: "
          f"{differ} of {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
