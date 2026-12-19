"""Rehaul Stage 1, Part C: which names and numbers did paragraph keys (F1) lose?

Read-only, no model call: reads the saved Stage 0 replies in
benchmarks/results/rehaul_a_format_check/calls.jsonl. For every marker (the one name
or number unique to a sentence of the invented passage) that an F1 reply lost, it
prints the seed, the turn, the source sentence and the reply sentence that best
matches it under the same paragraph key, and classifies the loss:

    changed  a number value the source paragraph lacks, in the reply sentence nearest
             the marker's place ("By 2019" written as "In nineteen nineteen")
    vague    a reply sentence still shares a content word with the source sentence:
             the sentence is there, its name or number left out or made general
    dropped  no reply sentence in that paragraph shares a content word with it

    uv run python scripts/f1_marker_losses.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import check_format as cf
from thesis_tool.meaning_checks import numbers_in

FOLDER = cf.PROJECT_DIR / "benchmarks" / "results" / "rehaul_a_format_check"
WORD = re.compile(r"[A-Za-z]+|\d+")
STOP = {"the", "a", "an", "of", "to", "and", "in", "for", "that", "it", "its", "was", "had",
        "has", "been", "with", "as", "by", "from", "this", "these", "their", "they", "one"}  # fmt: skip


def content(text: str) -> set[str]:
    """Content words, with a plural -s removed ("steps" and "step" match)."""
    return {w.lower().removesuffix("s") for w in WORD.findall(text)} - STOP


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def claims_new_number(paragraph: tuple, marker: str, reply_paragraph: str) -> bool:
    """Whether a number value the source paragraph lacks sits in a reply sentence
    whose place in the paragraph is nearest this marker's sentence, among the
    paragraph's number markers ("In nineteen nineteen" opens the paragraph, as
    "By 2019" did)."""
    source = " ".join(text for text, _ in paragraph)
    written = sentences(reply_paragraph)
    numeric = [(j / len(paragraph), m) for j, (_, m) in enumerate(paragraph) if m.isdigit()]
    for k, sentence in enumerate(written):
        if numbers_in(sentence) - numbers_in(source):
            place = k / len(written)
            if min(numeric, key=lambda item: abs(item[0] - place))[1] == marker:
                return True
    return False


def classify(paragraph: tuple, source: str, marker: str, reply_paragraph: str) -> str:
    """changed: a new number value nearest this number marker's place; vague: a
    reply sentence still shares a content word with the source sentence; dropped:
    none does."""
    if marker.isdigit() and claims_new_number(paragraph, marker, reply_paragraph):
        return "changed"
    others = content(source) - {marker.lower()}
    if any(others & content(s) for s in sentences(reply_paragraph)):
        return "vague"
    return "dropped"


def losses() -> list[dict]:
    lines = (FOLDER / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    calls = [json.loads(line) for line in lines if line.strip()]
    found = []
    for call in calls:
        if call["format"] != "F1":
            continue
        reply = cf.shape_report("F1", call["content"])["reply"]
        verdicts, _ = cf.placements("F1", reply)
        for i, paragraph in enumerate(cf.PASSAGE):
            for source, marker in paragraph:
                if verdicts.get(marker) != "missing":
                    continue
                paragraph_text = reply.get(f"p{i}", "") if reply else ""
                written = sentences(paragraph_text)
                scored = sorted(
                    ((len(content(source) & content(s)), s) for s in written), reverse=True
                )
                shared, best = scored[0] if scored else (0, None)
                found.append({
                    "seed": call["seed"], "turn": call["turn"], "marker": marker,
                    "source": source, "written": best, "shared_words": shared,
                    "kind": classify(paragraph, source, marker, paragraph_text),
                })  # fmt: skip
    return found


def main(argv: list[str] | None = None) -> int:
    found = losses()
    for loss in found:
        print(f"seed {loss['seed']} turn {loss['turn']} [{loss['marker']}] {loss['kind']}\n"
              f"  source:  {loss['source']}\n  written: {loss['written']}")  # fmt: skip
    print(f"\n{len(found)} lost; by marker {dict(Counter(f['marker'] for f in found))}; "
          f"by turn {dict(Counter(f['turn'] for f in found))}; "
          f"by kind {dict(Counter(f['kind'] for f in found))}")
    seeds = Counter((f["marker"], f["turn"]) for f in found)
    print(f"marker and turn: {dict(seeds)}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
