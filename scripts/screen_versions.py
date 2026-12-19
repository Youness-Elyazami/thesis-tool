"""Rehaul Stage 1, Part E: the automatic screen, with its rules fixed before the runs.

Read-only. Takes E0 (the first run), the repeat of E0 and each version as pairs of
run_stress.py folders, totals the 24 texts of both conditions with
compare_versions.py, and drops a version before the blind reading if any rule is
true against E0 (the first run):

    1. more missing keywords in total
    2. any text delivered with leaked instructions, or more texts with repeated clauses
    3. more than 3 additional meaning warnings in total
    4. more than 3 additional names or numbers lost; for E2 and ALL, any more than
       the worse of the two E0 runs (keeping paragraph breaks never makes up for
       lost content)
    5. more than 2 additional texts outside the word-count limit
    6. more invalid or unfinished texts (a text counts once if any of its replies
       was invalid, it is unfinished, or no text was delivered)

No significance claim is made: 12 passages are a development check.

    uv run python scripts/screen_versions.py --e0 NO_I1 I1 --repeat NO_I1 I1 \\
        --version E1 NO_I1 I1 [--version ...] [--json new_file.json]
"""

import argparse
import json
import sys
from pathlib import Path

import compare_versions as cv

STRICT_CONTENT = ("E2", "ALL")  # versions with paragraph keys


def invalid_or_unfinished(report: dict) -> int:
    facts = [f for c in cv.CONDITIONS for f in report["facts"][c].values()]
    failed = sum(len(v) for v in report["failed_passages"].values())
    return failed + sum(bool(f["invalid_replies"] or f["unfinished"]) for f in facts)


def figures(report: dict) -> dict:
    both = report["totals"]["both"]
    return {
        "missing_keywords": both["missing_keywords"],
        "texts_leaked_instructions": both["texts_leaked_instructions"],
        "texts_repeated_clauses": both["texts_repeated_clauses"],
        "meaning_warnings": both["meaning_warnings"],
        "names_numbers_lost": both["names_numbers_lost"],
        "outside_word_limit": both["outside_word_limit"],
        "invalid_or_unfinished": invalid_or_unfinished(report),
    }


def screen(name: str, version: dict, e0: dict, repeat: dict) -> list[str]:
    """The rules that drop the version; empty if it passes."""
    dropped = []
    if version["missing_keywords"] > e0["missing_keywords"]:
        dropped.append(f"1: missing keywords {version['missing_keywords']} > {e0['missing_keywords']}")
    if version["texts_leaked_instructions"]:
        dropped.append(f"2: {version['texts_leaked_instructions']} text(s) with leaked instructions")
    if version["texts_repeated_clauses"] > e0["texts_repeated_clauses"]:
        dropped.append(f"2: texts with repeated clauses {version['texts_repeated_clauses']} > "
                       f"{e0['texts_repeated_clauses']}")  # fmt: skip
    if version["meaning_warnings"] - e0["meaning_warnings"] > 3:
        dropped.append(f"3: meaning warnings {version['meaning_warnings']} vs "
                       f"{e0['meaning_warnings']} (more than 3 additional)")  # fmt: skip
    lost = version["names_numbers_lost"]
    if name in STRICT_CONTENT:
        worse = max(e0["names_numbers_lost"], repeat["names_numbers_lost"])
        if lost > worse:
            dropped.append(f"4 (strict): names/numbers lost {lost} > {worse}, the worse E0 run")
    elif lost - e0["names_numbers_lost"] > 3:
        dropped.append(f"4: names/numbers lost {lost} vs {e0['names_numbers_lost']} "
                       "(more than 3 additional)")
    if version["outside_word_limit"] - e0["outside_word_limit"] > 2:
        dropped.append(f"5: outside the word-count limit {version['outside_word_limit']} vs "
                       f"{e0['outside_word_limit']} (more than 2 additional)")  # fmt: skip
    if version["invalid_or_unfinished"] > e0["invalid_or_unfinished"]:
        dropped.append(f"6: invalid or unfinished texts {version['invalid_or_unfinished']} > "
                       f"{e0['invalid_or_unfinished']}")  # fmt: skip
    return dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e0", nargs=2, required=True, metavar=("NO_I1", "I1"))
    parser.add_argument("--repeat", nargs=2, required=True, metavar=("NO_I1", "I1"))
    parser.add_argument("--version", nargs=3, action="append", required=True,
                        metavar=("NAME", "NO_I1", "I1"))  # fmt: skip
    parser.add_argument("--json", type=Path, help="also write the screen to this new file")
    args = parser.parse_args(argv)
    e0 = figures(cv.version_report(tuple(map(Path, args.e0))))
    repeat = figures(cv.version_report(tuple(map(Path, args.repeat))))
    result = {"E0": {"figures": e0}, "E0 repeat": {"figures": repeat,
                                                    "dropped_by": screen("E0 repeat", repeat, e0, repeat)}}  # fmt: skip
    for name, no_i1, i1 in args.version:
        found = figures(cv.version_report((Path(no_i1), Path(i1))))
        result[name] = {"figures": found, "dropped_by": screen(name, found, e0, repeat)}
    for name, entry in result.items():
        verdict = entry.get("dropped_by")
        state = "reference" if verdict is None else ("DROPPED: " + "; ".join(verdict)
                                                     if verdict else "passes")  # fmt: skip
        print(f"{name}: {entry['figures']}\n  -> {state}")
    if args.json:
        with args.json.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
