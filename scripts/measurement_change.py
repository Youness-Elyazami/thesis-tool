"""Session 2 measurement change: words rated by a rarer lemma than the form used.

Three steps, each writing new files and never overwriting one:

    uv run python scripts/measurement_change.py audit benchmarks/results/s2_measurement_change
    uv run python scripts/measurement_change.py profile benchmarks/results/s2_measurement_change/profiles_before.jsonl
    (change the profiler)
    uv run python scripts/measurement_change.py profile benchmarks/results/s2_measurement_change/profiles_after.jsonl
    uv run python scripts/measurement_change.py compare benchmarks/results/s2_measurement_change

`profile --rule general` profiles with the rejected general rule instead (every
content word whose lemma is at least ten times rarer than its form is rated as
written), for comparison. `audit` lists every content word of the 100 stress sources
whose spaCy lemma is at least ten times rarer than the form in the text.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from wordfreq import zipf_frequency

from thesis_tool import profiler as profiler_module
from thesis_tool.profiler import (
    PARAGRAPH_BREAK,
    _is_content,
    _is_word,
    get_profiler,
    unwrap_lines,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_DIR / "benchmarks" / "data" / "b2_stress_100.json"
MUCH_RARER_ZIPF = 1.0  # a Zipf point is a factor of ten in frequency


def passages() -> list[dict]:
    return json.loads(CORPUS.read_text(encoding="utf-8"))["passages"]


def new_file(path: Path):
    if path.exists():
        sys.exit(f"{path} exists; benchmark files are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8", newline="\n")


def rated_tokens(profiler, text: str):
    """The content tokens that diagnose() rates, as it selects them."""
    tokens = [
        token
        for doc in profiler._nlp.pipe(PARAGRAPH_BREAK.split(unwrap_lines(text)))
        for token in doc
        if _is_word(token)
    ]
    names = profiler._name_forms(tokens)
    return [
        t
        for t in tokens
        if t.pos_ != "PROPN"
        and (t.is_lower or t.lower_ not in names)
        and _is_content(t)
    ]


def audit(out_dir: Path) -> None:
    profiler = get_profiler()
    found: dict[tuple[str, str, str], dict] = defaultdict(lambda: {"ids": set(), "n": 0})
    for passage in passages():
        for token in rated_tokens(profiler, passage["source_text"]):
            form, lemma = token.lower_, token.lemma_.lower()
            gap = zipf_frequency(form, "en") - zipf_frequency(lemma, "en")
            if lemma != form and gap >= MUCH_RARER_ZIPF:
                entry = found[form, lemma, token.pos_]
                entry["ids"].add(passage["id"])
                entry["n"] += 1
    rows = []
    for (form, lemma, pos), entry in found.items():
        by_lemma = profiler.lookup(lemma, pos)[0].name
        by_form = profiler.lookup(form, pos)[0].name
        if form in profiler_module.FORM_RATED:
            decision = "rated as written (FORM_RATED)"
        elif by_lemma == by_form:
            decision = "unchanged: same level either way"
        elif pos != "NOUN":
            decision = f"unchanged: tagged {pos}, outside the noun-only exception"
        else:
            decision = "unchanged: the lemma is this noun's own dictionary form"
        rows.append(
            {
                "form": form,
                "spacy_lemma": lemma,
                "pos": pos,
                "zipf_form": round(zipf_frequency(form, "en"), 2),
                "zipf_lemma": round(zipf_frequency(lemma, "en"), 2),
                "level_by_lemma": by_lemma,
                "level_by_form": by_form,
                "tokens": entry["n"],
                "passages": len(entry["ids"]),
                "passage_ids": " ".join(sorted(entry["ids"])),
                "decision": decision,
            }
        )
    rows.sort(key=lambda r: (r["decision"], r["zipf_lemma"] - r["zipf_form"], r["form"]))
    with new_file(out_dir / "lemma_form_audit.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} words written to {out_dir / 'lemma_form_audit.csv'}")


def general_rule(token) -> str:
    """The rejected alternative: any much rarer lemma is replaced by the form."""
    form, lemma = token.lower_, token.lemma_.lower()
    gap = zipf_frequency(form, "en") - zipf_frequency(lemma, "en")
    return form if gap >= MUCH_RARER_ZIPF else lemma


def profile(out: Path, rule: str) -> None:
    if rule == "general":
        profiler_module.rated_lemma = general_rule
    profiler = get_profiler()
    with new_file(out) as handle:
        for passage in passages():
            d = profiler.diagnose(passage["source_text"])
            row = {
                "id": passage["id"],
                "composite_score": d.composite_score,
                "overall_level": d.overall_level,
                "lexical_score": d.lexical_score,
                "syntactic_score": d.syntactic_score,
                "rated_words": {
                    word: level
                    for level, words in d.lexical.cefr_examples.items()
                    for word in words
                },
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"100 profiles written to {out}")


def load(path: Path) -> dict[str, dict]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["id"]: row for row in rows}


def compare(folder: Path, after_name: str, out_name: str) -> None:
    before = load(folder / "profiles_before.jsonl")
    after = load(folder / after_name)
    changes = []
    for pid, old in before.items():
        new = after[pid]
        if (old["composite_score"], old["overall_level"]) == (
            new["composite_score"],
            new["overall_level"],
        ):
            continue
        gone = {w: l for w, l in old["rated_words"].items() if new["rated_words"].get(w) != l}
        came = {w: l for w, l in new["rated_words"].items() if old["rated_words"].get(w) != l}
        reason = "; ".join(
            [f"{w} ({l}) no longer rated" for w, l in gone.items()]
            + [f"{w} rated {l}" for w, l in came.items()]
        )
        changes.append(
            {
                "id": pid,
                "composite_before": old["composite_score"],
                "composite_after": new["composite_score"],
                "composite_change": round(new["composite_score"] - old["composite_score"], 2),
                "level_before": old["overall_level"],
                "level_after": new["overall_level"],
                "lexical_before": old["lexical_score"],
                "lexical_after": new["lexical_score"],
                "syntactic_unchanged": old["syntactic_score"] == new["syntactic_score"],
                "reason": reason or "UNEXPLAINED",
            }
        )
    fields = [
        "id", "composite_before", "composite_after", "composite_change", "level_before",
        "level_after", "lexical_before", "lexical_after", "syntactic_unchanged", "reason",
    ]  # fmt: skip
    with new_file(folder / f"{out_name}.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(changes)
    levels = sum(c["level_before"] != c["level_after"] for c in changes)
    unexplained = sum(c["reason"] == "UNEXPLAINED" or not c["syntactic_unchanged"] for c in changes)
    print(
        f"{len(changes)} of {len(before)} passages changed composite or level; "
        f"{levels} changed level; {unexplained} unexplained."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("audit").add_argument("out_dir", type=Path)
    step = sub.add_parser("profile")
    step.add_argument("out", type=Path)
    step.add_argument("--rule", choices=("exceptions", "general"), default="exceptions")
    step = sub.add_parser("compare")
    step.add_argument("folder", type=Path)
    step.add_argument("--after", default="profiles_after.jsonl")
    step.add_argument("--name", default="changes")
    args = parser.parse_args(argv)
    if args.step == "audit":
        audit(args.out_dir)
    elif args.step == "profile":
        profile(args.out, args.rule)
    else:
        compare(args.folder, args.after, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
