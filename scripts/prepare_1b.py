"""Rehaul Stage 1b, Part C: write the 12 passages with their target and KEEP words.

EASIER sources: the first two paragraphs of six passages of b2_stress_100.json,
with the passage's own target keywords that occur in them. HARDER sources: six full
passages of rehaul_baseline_12.json with their own target keywords. KEEP words are
matched by lemma; one not found as listed is reported. Writes a new file in the
run_stress.py corpus format (easier passages first, so --limit 6 runs only them),
plus a "group" and a "keep_words" field per passage.

    uv run python scripts/prepare_1b.py benchmarks/data/rehaul_1b_passages.json
"""

import argparse
import json
import sys
from pathlib import Path

from thesis_tool.adapter import _split_paragraphs, word_count
from thesis_tool.profiler import get_profiler
from thesis_tool.two_step import found_words

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data"
EASIER = {
    "STRESS-043": ["psychologist", "abilities", "students", "mistakes", "brain"],
    "STRESS-048": ["psychologists", "activity", "children", "money", "interest"],
    "STRESS-023": ["platforms", "users", "data", "advertising", "content"],
    "STRESS-067": ["games", "culture", "art", "players", "design"],
    "STRESS-061": ["languages", "speakers", "communities", "governments", "children"],
    "STRESS-100": ["libraries", "books", "information", "taxes", "volunteers"],
}
HARDER = {
    "BENCH-38": ["social media platforms", "human reviewers", "culture", "elections",
                 "misinformation"],
    "BENCH-06": ["species", "urban", "neighbourhood", "traffic", "insects"],
    "BENCH-02": ["attention", "information", "tasks", "drivers", "phone"],
    "BENCH-09": ["community gardens", "soil", "carbon", "landfill", "residents"],
    "BENCH-08": ["habitat", "wildlife", "populations", "species", "tunnels"],
    "BENCH-41": ["soil", "farming", "carbon", "fertiliser", "climate"],
}  # fmt: skip


def passages(name: str) -> dict[str, dict]:
    corpus = json.loads((DATA / name).read_text(encoding="utf-8"))
    return {p["id"]: p for p in corpus["passages"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new file")
    args = parser.parse_args(argv)
    profiler = get_profiler()
    stress, baseline = passages("b2_stress_100.json"), passages("rehaul_baseline_12.json")
    out = []
    for group, ids, corpus in (("easier", EASIER, stress), ("harder", HARDER, baseline)):
        for pid, keep in ids.items():
            passage = corpus[pid]
            text = passage["source_text"]
            if group == "easier":
                text = "\n\n".join(_split_paragraphs(text)[0][:2])
            targets = found_words(profiler, text, passage["target_keywords"])
            missing = [w for w in keep if not found_words(profiler, text, [w])]
            if missing:
                raise SystemExit(f"{pid}: KEEP words not found as listed: {missing}")
            diagnosis = profiler.diagnose(text)
            out.append({
                "id": pid, "group": group, "discipline": passage.get("discipline", ""),
                "source_text": text, "target_keywords": targets, "keep_words": keep,
                "keywords": [k for k in passage.get("keywords", []) if k["keyword"] in targets],
                "expected_polysemes_or_idioms": passage.get("expected_polysemes_or_idioms", []),
                "source_profile": {
                    "word_count": word_count(text), "level": diagnosis.overall_level,
                    "composite": diagnosis.composite_score,
                },
            })  # fmt: skip
            print(pid, group, out[-1]["source_profile"], "targets", targets)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {"name": "rehaul_1b_passages", "description": __doc__.splitlines()[0],
             "passages": out}, handle, ensure_ascii=False, indent=2,
        )  # fmt: skip
        handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
