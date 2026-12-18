"""Pair check for two benchmark results: does each i+1 text measure clearly harder?

Each argument is a result folder, its results.jsonl, or a stress_full_audit.json.
The first plays the "without i+1" text of each passage, the second the "i+1" text.
Pass rates come with a 95% Wilson interval. Each passage is judged with `thesis_tool.pairs.pair_check` on the stored
adapted level and composite score; nothing is measured again.

    uv run python scripts/check_pairs.py benchmarks/results/stress_v13_100 \\
        benchmarks/results/stress_v13_100_targetB1

The two 7 December folders only test this script: both ran the i+1 condition (base
A2 and base A2+), on the corpus STAT was tuned on. The thesis pass rate comes from
new passages generated in both experimental conditions.
"""

import argparse
import json
import sys
from pathlib import Path

from thesis_tool.pairs import MIN_PAIR_GAP, PairText, pair_check, wilson_interval
from thesis_tool.profiler import GRANULAR_LEVELS


def load(path: Path) -> dict[str, dict]:
    """Results by passage id, from a folder, a .jsonl file or an audit .json file."""
    if path.is_dir():
        path = path / "results.jsonl"
    content = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        rows = json.loads(content)["results"]
    else:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def text(row: dict) -> PairText:
    return PairText(row["adaptation"]["adapted_level"], row["after_profile"]["composite_score"])


def within_half_step(row: dict) -> bool:
    adapted, target = row["adaptation"]["adapted_level"], row["adaptation"]["target_level"]
    return abs(GRANULAR_LEVELS.index(adapted) - GRANULAR_LEVELS.index(target)) <= 1


def rate(label: str, passed: int, total: int) -> str:
    low, high = wilson_interval(passed, total)
    return f"{label}: {passed} of {total} ({passed / total:.0%}; 95% Wilson CI {low:.1%} to {high:.1%})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("without", type=Path, help='results playing "without i+1"')
    parser.add_argument("with_", metavar="with", type=Path, help='results playing "i+1"')
    args = parser.parse_args(argv)
    lower, upper = load(args.without), load(args.with_)
    ids = sorted(lower.keys() & upper.keys())
    if not ids:
        print("The two results share no passage id.")
        return 1
    for name, rows in ((args.without, lower), (args.with_, upper)):
        settings = next(iter(rows.values()))["settings"]
        print(f"{name}: {settings}")
    checks = {pid: pair_check(text(lower[pid]), text(upper[pid])) for pid in ids}
    n = len(ids)
    print(f"Rule: i+1 at least one level step AND at least {MIN_PAIR_GAP} composite points higher.")
    print(rate("Pass (both parts)", sum(c.status == "Pass" for c in checks.values()), n))
    print(rate("Level part alone", sum(c.level_ok for c in checks.values()), n))
    print(rate("Gap part alone", sum(c.gap_ok for c in checks.values()), n))
    close = [pid for pid in ids if within_half_step(lower[pid]) and within_half_step(upper[pid])]
    flat = [pid for pid in close if checks[pid].level_steps <= 0]
    print(
        f"Single-text band: {len(close)} of {n} pairs have both texts within one half-step "
        f"of their own target; {len(flat)} of those {len(close)} measure the same level or reverse."
    )
    print("Pairs where the two parts disagree:")
    for pid in ids:
        c = checks[pid]
        if c.level_ok != c.gap_ok:
            print(
                f"  {pid}: {c.without.level} {c.without.composite:.2f} -> {c.with_.level} "
                f"{c.with_.composite:.2f} (steps {c.level_steps:+d}, gap {c.gap:+.2f})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
