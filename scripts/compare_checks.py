"""Compare two 15-passage development checks run with run_stress.py.

Reports, per run: definition wording copied into the rewrite, CEFR level reached
against the target, keyword survival, words per sentence, attempts, warnings, the
length of the first rewriting prompt (from first_prompts.json, if present) and, from
Session 3, lost negation, changed numbers, lost caution and non-target words left
above the target. Both runs are measured again with the current profiler. Writes
comparison.json and comparison.md into the second folder and five side-by-side pairs
chosen with random seed 42.

    uv run python scripts/compare_checks.py benchmarks/results/baseline_15 \\
        benchmarks/results/s1_check_15
"""

import json
import random
import statistics as st
import sys
from pathlib import Path

from thesis_tool.adapter import Adapter, _definition_copies
from thesis_tool.meaning_checks import LOSS_KINDS
from thesis_tool.profiler import GRANULAR_LEVELS, get_profiler

PAIRS, SEED = 5, 42


def load(folder: Path) -> dict[str, dict]:
    audit = json.loads((folder / "stress_full_audit.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in audit["results"]}, audit["settings"]


def definitions(profiler, result: dict) -> list[str]:
    """Every automatic WordNet definition STAT had for the source, in either version:
    keyword senses, Diagnosis drawer meanings, idioms and contextual (background)
    senses. The same set is used for both runs."""
    source = result["source_text"]
    found = [k["sense"]["definition"] for k in result["keyword_verification"]["keywords"]
             if k.get("sense")]  # fmt: skip
    found += [i["meaning"] for i in result["detected_wsd_and_mwe_items"] if i["meaning"]]
    found += [m.definition for m in profiler.mwe_profile(source).expressions]
    tokens = profiler.tokens(source)
    found += [s.definition for _, s in profiler.contextual_senses(tokens) if s.depth_target]
    return list(dict.fromkeys(found))


class _NoModel:
    def chat(self, **_):
        raise RuntimeError("the comparison never calls the model")


def measures(profiler, result: dict, defs: list[str]) -> dict:
    target = result["adaptation"]["target_level"]
    source, adapted = result["source_text"], result["adapted_text"]
    after = profiler.diagnose(adapted)  # the current profiler, for both runs
    level = after.overall_level
    kws = [k for k in result["keyword_verification"]["keywords"] if k["in_source"]]
    copies = _definition_copies(source, adapted, defs)
    losses = Adapter(profiler, _NoModel()).losses(source, adapted)
    above = profiler.words_above(adapted, target, [k["keyword"] for k in kws], source)
    return {
        **{f"lost_{kind}": sum(l.kind == kind for l in losses) for kind in LOSS_KINDS},
        "hard_words_left": len(above),
        "composite": after.composite_score,
        "target": target,
        "level": level,
        "steps_from_target": GRANULAR_LEVELS.index(level) - GRANULAR_LEVELS.index(target),
        "keywords": len(kws),
        "survived": sum(bool(k["survived"]) for k in kws),
        "words_per_sentence": after.syntactic.mean_sentence_length,
        "copies": copies,
        "attempts": result["adaptation"]["attempts"],
        "warnings": len(result["warnings"]),
        "dictionary_failed": any(
            "dictionary" in e.get("failed_checks", [])
            for e in result["keyword_verification"]["attempt_log"]
        ),
    }


def prompt_words(folder: Path) -> dict[str, int]:
    path = folder / "first_prompts.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {pid: v["instruction_words"] for pid, v in data.items()}


def summary(rows: list[dict], prompts: dict[str, int]) -> dict:
    steps = [r["steps_from_target"] for r in rows]
    return {
        "passages": len(rows),
        "passages_with_copied_definition_wording": sum(bool(r["copies"]) for r in rows),
        "copied_runs": sum(len(r["copies"]) for r in rows),
        "on_target": sum(s == 0 for s in steps),
        "within_half_level": sum(abs(s) <= 1 for s in steps),
        "mean_steps_from_target": round(st.mean(steps), 2),
        "mean_abs_steps_from_target": round(st.mean(map(abs, steps)), 2),
        "keywords_survived": f"{sum(r['survived'] for r in rows)}/{sum(r['keywords'] for r in rows)}",
        "mean_words_per_sentence": round(st.mean(r["words_per_sentence"] for r in rows), 2),
        "mean_attempts": round(st.mean(r["attempts"] for r in rows), 2),
        "mean_warnings": round(st.mean(r["warnings"] for r in rows), 2),
        "dictionary_check_failed_in_some_attempt": sum(r["dictionary_failed"] for r in rows),
        **{
            f"passages_with_lost_{kind}": sum(bool(r[f"lost_{kind}"]) for r in rows)
            for kind in LOSS_KINDS
        },
        **{f"lost_{kind}_total": sum(r[f"lost_{kind}"] for r in rows) for kind in LOSS_KINDS},
        "above_target": sum(s > 0 for s in steps),
        "hard_words_left_total": sum(r["hard_words_left"] for r in rows),
        "mean_composite": round(st.mean(r["composite"] for r in rows), 2),
        "mean_instruction_words_first_prompt": (
            round(st.mean(prompts.values()), 1) if prompts else None
        ),
    }


def main(argv: list[str]) -> int:
    before_dir, after_dir = map(Path, argv[1:3])
    (before, s1), (after, s2) = load(before_dir), load(after_dir)
    # Settings added later (auto_explain, Session 3) are compared only when both have them.
    shared = (s1.keys() & s2.keys()) - {"commit"}
    if {k: s1[k] for k in shared} != {k: s2[k] for k in shared}:
        raise SystemExit(f"different settings: {s1} vs {s2}")
    ids = sorted(set(before) & set(after))
    profiler = get_profiler()
    table = {}
    for pid in ids:
        defs = definitions(profiler, before[pid])
        table[pid] = {
            "before": measures(profiler, before[pid], defs),
            "after": measures(profiler, after[pid], defs),
        }
    pb, pa = prompt_words(before_dir), prompt_words(after_dir)
    report = {
        "settings": s2 | {"commits": [s1["commit"], s2["commit"]]},
        "before": summary([table[p]["before"] for p in ids], pb),
        "after": summary([table[p]["after"] for p in ids], pa),
        "per_passage": table,
        "pairs_seed": SEED,
        "pairs": random.Random(SEED).sample(ids, PAIRS),
    }
    with (after_dir / "comparison.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    lines = [
        f"# {before_dir.name} vs {after_dir.name}",
        "",
        f"Settings: {s2['condition']}, Base {s2['target_level']}, {s2['model']}, "
        f"first {len(ids)} passages; commits {s1['commit']} -> {s2['commit']}.",
        "",
        f"| Measure | {before_dir.name} | {after_dir.name} |",
        "|---|---|---|",
    ]
    for key in report["before"]:
        lines.append(f"| {key} | {report['before'][key]} | {report['after'][key]} |")
    lines += ["", "## Per passage", "",
              "| Passage | Level before | Level after | Copies before | Copies after |",
              "|---|---|---|---|---|"]  # fmt: skip
    for pid in ids:
        b, a = table[pid]["before"], table[pid]["after"]
        lines.append(
            f"| {pid} | {b['level']} | {a['level']} | {'; '.join(b['copies']) or '-'} "
            f"| {'; '.join(a['copies']) or '-'} |"
        )
    lines += ["", f"## Side-by-side pairs (random seed {SEED})", ""]
    for pid in report["pairs"]:
        lines += [
            f"### {pid}", "",
            f"**Source** ({before[pid]['before_profile']['overall_level']}):", "",
            before[pid]["source_text"], "",
            f"**{before_dir.name}** ({table[pid]['before']['level']}):", "",
            before[pid]["adapted_text"], "",
            f"**{after_dir.name}** ({table[pid]['after']['level']}):", "",
            after[pid]["adapted_text"], "",
        ]  # fmt: skip
    (after_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                             newline="\n")  # fmt: skip
    print(json.dumps({"before": report["before"], "after": report["after"],
                      "pairs": report["pairs"]}, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
