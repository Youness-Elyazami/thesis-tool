"""Choose the 12 Rehaul baseline passages (E0 and every Stage 1 run use the same 12).

Passages of benchmarks/b2_benchmark_50.json with 230-255 words (STAT's word count)
are sorted by id, and 12 are drawn with random.Random(42).sample. If fewer than 12
qualify, the 12 closest to that range are taken instead. Writes the ids, with their
word counts, and a corpus file in the {"passages": [...]} shape run_stress.py reads.
Refuses to overwrite either file.

    uv run python scripts/select_baseline.py
"""

import json
import random
import sys
from pathlib import Path

from thesis_tool.adapter import word_count

PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_DIR / "benchmarks" / "b2_benchmark_50.json"
IDS_FILE = PROJECT_DIR / "benchmarks" / "data" / "rehaul_baseline_ids.json"
CORPUS_FILE = PROJECT_DIR / "benchmarks" / "data" / "rehaul_baseline_12.json"
LOW, HIGH, COUNT, SEED = 230, 255, 12, 42


def choose(passages: list[dict]) -> list[dict]:
    """The 12 passages, in the order random.sample drew them."""
    by_id = sorted(passages, key=lambda p: p["id"])
    fits = [p for p in by_id if LOW <= word_count(p["source_text"]) <= HIGH]
    if len(fits) < COUNT:  # the closest to the range, nearest first
        distance = lambda p: max(LOW - word_count(p["source_text"]),  # noqa: E731
                                 word_count(p["source_text"]) - HIGH, 0)  # fmt: skip
        return sorted(by_id, key=distance)[:COUNT]
    return random.Random(SEED).sample(fits, COUNT)


def main() -> int:
    passages = json.loads(SOURCE.read_text(encoding="utf-8"))
    chosen = choose(passages)
    ids = {
        "source": SOURCE.name,
        "rule": f"{LOW}-{HIGH} words, sorted by id, random.Random({SEED}).sample(k={COUNT})",
        "eligible": sum(LOW <= word_count(p["source_text"]) <= HIGH for p in passages),
        "ids": [p["id"] for p in chosen],
        "word_counts": {p["id"]: word_count(p["source_text"]) for p in chosen},
    }
    for path, data in ((IDS_FILE, ids), (CORPUS_FILE, {"passages": chosen})):
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(ids, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
