"""Rehaul Stage 1b, Part F: a 15-minute reading of the two-step texts (not blind).

Draws 2 easier and 1 harder passage with random.Random(42) and writes, into a new
folder, one HTML page (the source, then the A2 and A2+ versions, labelled) and one
rating sheet with a row for each of the 6 texts.

    uv run python scripts/reading_1b.py --passages benchmarks/data/rehaul_1b_passages.json \\
        --a2 benchmarks/results/rehaul_1b_a2 --a2plus benchmarks/results/rehaul_1b_a2plus \\
        --out-dir benchmarks/results/rehaul_1b_reading
"""

import argparse
import html
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from reading_packet import paragraphs
from run_two_step import read_jsonl

SEED = 42
COLUMNS = ("Passage", "Version", "Could you use it in class? (yes / after small edits / no)",
           "Lost details (count)", "Vague swaps (count)", "Wrong meaning (count)",
           "Comment")  # fmt: skip
USE = ("yes", "after small edits", "no")
GUIDE = """
<p><b>How to rate (about 15 minutes).</b> For each passage read the source, then the
A2 and the A2+ version. Both versions were made from the same base text with easier
words. Enter one row per text in <code>rating_sheet.xlsx</code>.</p>
<ul>
<li><b>Could you use it in class?</b> yes, after small edits, or no.</li>
<li><b>Lost details (count):</b> a fact, example, reason or number of the source that is
missing.</li>
<li><b>Vague swaps (count):</b> a specific word replaced by a general one that loses
information.</li>
<li><b>Wrong meaning (count):</b> a statement the source does not make, or a changed
fact.</li>
</ul>
"""


def draw(corpus: list[dict]) -> list[dict]:
    """2 easier and 1 harder passage, in that order, with one seeded generator."""
    rng = random.Random(SEED)
    chosen = []
    for group, count in (("easier", 2), ("harder", 1)):
        ids = sorted(p["id"] for p in corpus if p["group"] == group)
        chosen += rng.sample(ids, count)
    return [next(p for p in corpus if p["id"] == pid) for pid in chosen]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--a2plus", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    corpus = json.loads(args.passages.read_text(encoding="utf-8"))["passages"]
    versions = {
        name: {row["id"]: row["text"] for row in read_jsonl(folder / "results.jsonl")}
        for name, folder in (("A2", args.a2), ("A2+", args.a2plus))
    }
    chosen = draw(corpus)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>STAT Stage 1b: reading of the two-step texts</title><style>",
        "body{font-family:Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;"
        "line-height:1.55;color:#222}h1{font-size:1.5rem}h2{margin-top:3rem;border-top:2px "
        "solid #444;padding-top:1rem}h3{margin:1.6rem 0 .4rem}.source{background:#f3f1ea;"
        "padding:.6rem 1rem;border-left:4px solid #8a7f5a}.text{padding:.2rem 1rem;"
        "border-left:4px solid #9aa7b8}.guide{background:#eef2f6;padding:.6rem 1rem}"
        "@media print{h2{page-break-before:always}}",
        "</style></head><body><h1>STAT Stage 1b: reading of the two-step texts</h1>",
        f"<div class='guide'>{GUIDE}</div>",
    ]
    book = Workbook()
    sheet = book.active
    sheet.title = "Ratings"
    sheet.append(COLUMNS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for number, passage in enumerate(chosen, 1):
        label = f"Passage {number} ({passage['id']}, {passage['group']} source)"
        parts.append(f"<h2>{html.escape(label)}</h2>")
        source = paragraphs(passage["source_text"])
        parts.append(f"<h3>Source</h3><div class='source'>{source}</div>")
        for name, texts in versions.items():
            parts.append(f"<h3>{name} version</h3>"
                         f"<div class='text'>{paragraphs(texts[passage['id']])}</div>")  # fmt: skip
            sheet.append([label, name])
    parts.append("</body></html>")
    last = sheet.max_row
    use = DataValidation(type="list", formula1=f'"{",".join(USE)}"', allow_blank=True)
    counts = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0",
                            allow_blank=True, error="Enter a count of 0 or more.")  # fmt: skip
    for validation, columns in ((use, "C"), (counts, "DEF")):
        sheet.add_data_validation(validation)
        for column in columns:
            validation.add(f"{column}2:{column}{last}")
    for column, width in zip("ABCDEFG", (34, 9, 22, 12, 12, 12, 50)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "C2"
    with (args.out_dir / "reading.html").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(parts) + "\n")
    book.save(args.out_dir / "rating_sheet.xlsx")
    print("Passages:", ", ".join(p["id"] for p in chosen))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
