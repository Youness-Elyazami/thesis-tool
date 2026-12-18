"""Run the deterministic meaning checks on saved source/rewrite pairs. Generates nothing.

Reads a run folder's stress_full_audit.json, applies the Session 3 checks (lost
negation, changed numbers, lost caution) to every saved pair, counts raw negation
differences for comparison, and prints a sample of flagged caution cases (random
seed 42) for the researcher to judge. Writes meaning_check.json and meaning_check.md
into a NEW folder.

    uv run python scripts/check_meaning.py benchmarks/results/stress_v13_100 \\
        --out-dir benchmarks/results/s3_caution_check_v13_100
"""

import argparse
import json
import random
import sys
from pathlib import Path

from thesis_tool.adapter import Adapter
from thesis_tool.meaning_checks import NEGATION
from thesis_tool.profiler import get_profiler

SAMPLE, SEED = 20, 42


class _NoModel:
    def chat(self, **_):
        raise RuntimeError("the meaning checks never call the model")


def check(folder: Path) -> dict:
    audit = json.loads((folder / "stress_full_audit.json").read_text(encoding="utf-8"))
    adapter = Adapter(get_profiler(), _NoModel())
    rows = []
    for result in audit["results"]:
        source, adapted = result["source_text"], result["adapted_text"]
        losses = adapter.losses(source, adapted)
        counts = [len(NEGATION.findall(t)) for t in (source, adapted)]
        rows.append({
            "id": result["id"],
            "negation_count_differs": counts[0] != counts[1],
            "fewer_negations": counts[1] < counts[0],
            "losses": [loss._asdict() for loss in losses],
        })  # fmt: skip
    return {"settings": audit["settings"], "rows": rows}


def summary(report: dict) -> dict:
    rows = report["rows"]

    def texts(kind: str) -> int:
        return sum(any(l["kind"] == kind for l in r["losses"]) for r in rows)

    return {
        "texts": len(rows),
        "negation_count_differs": sum(r["negation_count_differs"] for r in rows),
        "fewer_negations": sum(r["fewer_negations"] for r in rows),
        "texts_with_lost_negation": texts("negation"),
        "texts_with_changed_numbers": texts("numbers"),
        "texts_with_lost_caution": texts("caution"),
        "lost_caution_sentences": sum(
            l["kind"] == "caution" for r in rows for l in r["losses"]
        ),
    }


def sample(report: dict) -> list[dict]:
    flagged = [
        {"id": r["id"], **l} for r in report["rows"] for l in r["losses"] if l["kind"] == "caution"
    ]
    return random.Random(SEED).sample(flagged, min(SAMPLE, len(flagged)))


def markdown(folder: Path, totals: dict, cases: list[dict]) -> str:
    lines = [
        f"# Meaning checks on {folder.name}", "",
        "Generated nothing: the Session 3 checks applied to the saved pairs.", "",
        "| Measure | Texts |", "|---|---|",
        *(f"| {name.replace('_', ' ')} | {value} |" for name, value in totals.items()),
        "", f"## {len(cases)} sampled lost-caution cases (seed {SEED}), to judge by hand", "",
    ]  # fmt: skip
    for number, case in enumerate(cases, 1):
        lines += [
            f"{number}. **{case['id']}**", f"   - Source: {case['source']}",
            f"   - Rewrite: {case['rewrite']}", "   - Judgement: real loss / false alarm",
        ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists; results folders are never overwritten.")
    report = check(args.folder)
    totals, cases = summary(report), sample(report)
    args.out_dir.mkdir(parents=True)
    with (args.out_dir / "meaning_check.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump({**report, "summary": totals, "sample": cases}, f, ensure_ascii=False, indent=2)
    text = markdown(args.folder, totals, cases)
    (args.out_dir / "meaning_check.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
