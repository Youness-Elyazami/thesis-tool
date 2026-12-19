"""Rehaul Stage 1, Part F: a blind reading packet for the versions that passed the screen.

Five of the 12 passages are drawn with random.Random(42); for each, the texts
WITHOUT i+1 of E0 (the first run) and of every version given are shown under
letters, in an order drawn afresh for each passage with the operating system's
random source, so that no letter stands for the same version throughout. Writes,
into a new folder:

    reading_packet.html   source on top, the versions below it under letters
    rating_sheet.xlsx     one row per text: vague swaps, lost details, wrong
                          meaning or facts, sounds natural (1-4), comment
    answer_key_sha256.txt the checksum of the answer key, so it can be shown
                          later that the key was not changed

and the answer key itself into a separate new folder (--key-dir). The key is
never printed.

    uv run python scripts/reading_packet.py --out-dir benchmarks/results/rehaul_reading_packet \\
        --key-dir benchmarks/results/rehaul_reading_key --version E0 FOLDER --version E1 FOLDER
"""

import argparse
import hashlib
import html
import json
import math
import random
import secrets
import string
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

PASSAGES = 5
SEED = 42
COLUMNS = ("Passage", "Letter", "Vague swaps (count)", "Lost details (count)",
           "Wrong meaning or facts (count)", "Sounds natural (1 to 4)", "Comment")  # fmt: skip
GUIDE = """
<p><b>How to rate.</b> Read the source, then each lettered text. The letters are in a
new random order for every passage, so a letter does not stand for the same version
in different passages. Enter your ratings in <code>rating_sheet.xlsx</code>, one row
per text.</p>
<ul>
<li><b>Vague swaps (count):</b> a specific word replaced by one that loses information,
such as "country" becoming "place". "Regions" becoming "places" does not count if
nothing is lost.</li>
<li><b>Lost details (count):</b> a fact of the source that is missing from the text.</li>
<li><b>Wrong meaning or facts (count):</b> a statement the source does not make, or a
fact that was changed.</li>
<li><b>Sounds natural (1 to 4):</b> 4 means a fluent speaker could have written it;
1 means it is hard to read.</li>
</ul>
"""


def load(folder: Path) -> dict[str, dict]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return {row["id"]: row for row in rows}


def draw_passages(ids: list[str]) -> list[str]:
    return random.Random(SEED).sample(sorted(ids), PASSAGES)


def letter_orders(versions: list[str], passages: int, rng=secrets.SystemRandom()) -> list[list[str]]:
    """One random order of the versions per passage (letter i shows order[i]).

    Orders are drawn again until no letter shows the same version in more passages
    than it must (ceil(passages / versions)), and no two passages share one order
    where there are enough orders to choose from.
    """
    most = math.ceil(passages / len(versions))
    distinct = math.factorial(len(versions)) >= passages
    while True:
        orders = [rng.sample(versions, len(versions)) for _ in range(passages)]
        repeats = max(
            sum(order[i] == version for order in orders)
            for i in range(len(versions)) for version in versions
        )  # fmt: skip
        unique = len({tuple(o) for o in orders}) == passages
        if repeats <= most and (unique or not distinct):
            return orders


def paragraphs(text: str) -> str:
    return "".join(f"<p>{html.escape(p.strip())}</p>"
                   for p in text.replace("\r\n", "\n").split("\n\n") if p.strip())  # fmt: skip


def write_html(path: Path, packet: list[dict]) -> None:
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>STAT Stage 1: blind reading packet</title><style>",
        "body{font-family:Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;"
        "line-height:1.55;color:#222}h1{font-size:1.5rem}h2{margin-top:3rem;border-top:2px "
        "solid #444;padding-top:1rem}h3{margin:1.6rem 0 .4rem}.source{background:#f3f1ea;"
        "padding:.6rem 1rem;border-left:4px solid #8a7f5a}.text{padding:.2rem 1rem;"
        "border-left:4px solid #9aa7b8}.guide{background:#eef2f6;padding:.6rem 1rem}"
        "@media print{h2{page-break-before:always}}",
        "</style></head><body><h1>STAT Stage 1: blind reading packet</h1>",
        f"<div class='guide'>{GUIDE}</div>",
    ]
    for number, item in enumerate(packet, 1):
        parts.append(f"<h2>Passage {number} ({html.escape(item['id'])})</h2>")
        parts.append(f"<h3>Source</h3><div class='source'>{paragraphs(item['source'])}</div>")
        for letter, text in item["texts"]:
            parts.append(f"<h3>Text {letter}</h3><div class='text'>{paragraphs(text)}</div>")
    parts.append("</body></html>")
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(parts) + "\n")


def write_sheet(path: Path, packet: list[dict]) -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "Ratings"
    sheet.append(COLUMNS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for number, item in enumerate(packet, 1):
        for letter, _ in item["texts"]:
            sheet.append([f"Passage {number} ({item['id']})", letter])
    last = sheet.max_row
    counts = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0",
                            allow_blank=True, error="Enter a count of 0 or more.")  # fmt: skip
    natural = DataValidation(type="whole", operator="between", formula1="1", formula2="4",
                             allow_blank=True, error="Enter 1, 2, 3 or 4.")  # fmt: skip
    for validation, columns in ((counts, "CDE"), (natural, "F")):
        sheet.add_data_validation(validation)
        for column in columns:
            validation.add(f"{column}2:{column}{last}")
    for column, width in zip("ABCDEFG", (22, 8, 14, 14, 18, 14, 50)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "C2"
    if path.exists():
        raise SystemExit(f"{path} exists; it is never overwritten.")
    book.save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", nargs=2, action="append", required=True,
                        metavar=("NAME", "NO_I1_FOLDER"))  # fmt: skip
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--key-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for folder in (args.out_dir, args.key_dir):
        if folder.exists():
            raise SystemExit(f"{folder} exists; result folders are never overwritten.")
    runs = {name: load(Path(folder)) for name, folder in args.version}
    names = list(runs)
    shared = set.intersection(*(set(rows) for rows in runs.values()))
    chosen = draw_passages(list(shared))
    orders = letter_orders(names, len(chosen))
    packet, key = [], {}
    for pid, order in zip(chosen, orders):
        sources = {runs[n][pid]["source_text"] for n in names}
        if len(sources) != 1:
            raise SystemExit(f"{pid}: the versions do not share one source text.")
        letters = string.ascii_uppercase[: len(order)]
        packet.append({
            "id": pid, "source": sources.pop(),
            "texts": [(letter, runs[n][pid]["adapted_text"]) for letter, n in zip(letters, order)],
        })  # fmt: skip
        key[pid] = dict(zip(letters, order))
    args.out_dir.mkdir(parents=True)
    args.key_dir.mkdir(parents=True)
    write_html(args.out_dir / "reading_packet.html", packet)
    write_sheet(args.out_dir / "rating_sheet.xlsx", packet)
    key_bytes = (json.dumps({"seed_for_passages": SEED, "passages": chosen, "letters": key},
                            ensure_ascii=False, indent=2) + "\n").encode("utf-8")  # fmt: skip
    (args.key_dir / "answer_key.json").write_bytes(key_bytes)
    digest = hashlib.sha256(key_bytes).hexdigest()
    with (args.out_dir / "answer_key_sha256.txt").open("x", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest}  answer_key.json\n")
    print(f"Passages: {', '.join(chosen)}; versions per passage: {len(names)}; "
          f"texts to rate: {len(chosen) * len(names)}.")
    print(f"Packet: {args.out_dir}; answer key written to {args.key_dir} (not shown).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
