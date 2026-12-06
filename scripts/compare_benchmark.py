"""Compare two benchmark runs on the passages they share, as a Markdown table.

    .venv/Scripts/python scripts/compare_benchmark.py benchmarks/results/benchmark_full_audit.json \
        benchmarks/results/pilot_10_v2/benchmark_full_audit.json --per-passage
"""

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path

LOW_LEVELS = {"A1", "A1+", "A2", "A2+"}
NEGATION_WARNING = "The number of negations"


def load(path: Path) -> dict[str, dict]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    return {result["id"]: result for result in audit["results"]}


def metrics(runs: dict[str, dict], ids: list[str]) -> dict[str, str]:
    results = [runs[i] for i in ids]
    rows = [r["summary_row"] for r in results]
    n = len(ids)
    keywords = sum(len(r["target_keywords"]) for r in results)
    kept = sum(len(json.loads(x["survived_keywords"])) for x in rows)
    levels = Counter(x["adapted_level"] for x in rows)
    return {
        "Keywords kept": f"{kept}/{keywords} ({kept / keywords:.0%})",
        "Passages keeping all keywords": f"{sum(not json.loads(x['missing_keywords']) for x in rows)}/{n}",
        "Recovery requested (passages)": str(sum(bool(x["recovery_triggered"]) for x in rows)),
        "Recovery glosses requested": str(sum(int(x["comma_glosses_requested"]) for x in rows)),
        "Recovered keywords in final text": str(
            sum(len(r["keyword_verification"].get("recovered_with_gloss", [])) for r in results)
        ),
        "Glosses detected in text": str(sum(int(x["comma_glosses_detected"]) for x in rows)),
        "Reached A2+ or below": f"{sum(v for k, v in levels.items() if k in LOW_LEVELS)}/{n}",
        "Adapted levels": ", ".join(f"{k} {v}" for k, v in sorted(levels.items())),
        "Words / sentence": f"{st.mean(x['adapted_words_per_sentence'] for x in rows):.1f}",
        "Clauses / sentence": f"{st.mean(x['adapted_subordinate_clauses'] for x in rows):.2f}",
        "Lexical score": f"{st.mean(x['adapted_lexical_score'] for x in rows):.2f}",
        "Syntactic score": f"{st.mean(x['adapted_syntactic_score'] for x in rows):.2f}",
        "Composite (after)": f"{st.mean(r['after_profile']['composite_score'] for r in results):.2f}",
        "Above-target words left": f"{st.mean(len(r['remaining_above_target_words']) for r in results):.1f}",
        "Within 12% length": f"{sum(bool(x['within_parity']) for x in rows)}/{n}",
        "Negation warnings": str(
            sum(any(w.startswith(NEGATION_WARNING) for w in r["warnings"]) for r in results)
        ),
        "Instruction leaks": str(sum(bool(x["leaked_instructions"]) for x in rows)),
        "Attempts": ", ".join(
            f"{k} x{v}" for k, v in sorted(Counter(x["attempts"] for x in rows).items())
        ),
        "Seconds / passage": f"{st.mean(x['elapsed_ms'] for x in rows) / 1000:.1f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before", type=Path, help="earlier benchmark_full_audit.json")
    parser.add_argument("after", type=Path, help="later benchmark_full_audit.json")
    parser.add_argument("--per-passage", action="store_true", help="add one line per passage")
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    ids = sorted(before.keys() & after.keys())
    if not ids:
        raise SystemExit("The two runs share no passage ids.")
    old, new = metrics(before, ids), metrics(after, ids)
    print(f"{len(ids)} shared passages\n")
    print(f"| Metric | {args.before.parent.name} | {args.after.parent.name} |\n|---|---|---|")
    for name in old:
        print(f"| {name} | {old[name]} | {new[name]} |")
    if args.per_passage:
        print()
        for i in ids:
            o, n = before[i]["summary_row"], after[i]["summary_row"]
            print(
                f"{i} {after[i]['discipline'][:20]:20} "
                f"kept {len(json.loads(o['survived_keywords']))}->{len(json.loads(n['survived_keywords']))}"
                f"/{len(after[i]['target_keywords'])}  level {o['adapted_level']}->{n['adapted_level']}  "
                f"wps {o['adapted_words_per_sentence']}->{n['adapted_words_per_sentence']}  "
                f"above {len(before[i]['remaining_above_target_words'])}"
                f"->{len(after[i]['remaining_above_target_words'])}"
            )


if __name__ == "__main__":
    main()
