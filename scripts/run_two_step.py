"""Rehaul Stage 1b, under test: run the two-step pipeline (src/thesis_tool/two_step.py).

    base     source -> common base with easier words, for every passage of a file
    version  saved base -> the A2 or the A2+ version, one attempt per paragraph

Both versions are made from the same saved base folder, never from a new base.
Each run writes into a new folder: results.jsonl (one row per passage) and
stress_full_audit.json (settings, done ids, failures), so that run_info.py can
then write RUN_INFO.json.

    uv run python scripts/run_two_step.py base --passages benchmarks/data/rehaul_1b_passages.json \\
        --model qwen3.5:9b --out-dir benchmarks/results/rehaul_1b_base
    uv run python scripts/run_two_step.py version --level A2 \\
        --base-dir benchmarks/results/rehaul_1b_base --out-dir benchmarks/results/rehaul_1b_a2
"""

import argparse
import json
import sys
import time
from pathlib import Path

from run_benchmark import chat_client
from run_stress import commit

from thesis_tool import ollama_models
from thesis_tool.adapter import Adapter
from thesis_tool.profiler import get_profiler
from thesis_tool.two_step import VERSION_LEVELS, TwoStep

FIELDS = ("id", "group", "discipline", "source_text", "target_keywords", "keep_words")


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("base", "version"))
    parser.add_argument("--passages", type=Path, help="base: the passages file")
    parser.add_argument("--base-dir", type=Path, help="version: the saved base folder")
    parser.add_argument("--level", choices=tuple(VERSION_LEVELS), help="version: A2 or A2+")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--out-dir", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    if args.step == "base" and not args.passages:
        parser.error("base needs --passages")
    if args.step == "version" and not (args.base_dir and args.level):
        parser.error("version needs --base-dir and --level")
    args.out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a results folder

    if args.step == "base":
        corpus = json.loads(args.passages.read_text(encoding="utf-8"))
        rows = [{k: p.get(k) for k in FIELDS} for p in corpus["passages"]]
        source = args.passages.name
    else:
        rows = read_jsonl(args.base_dir / "results.jsonl")
        source = args.base_dir.name
    settings = {
        "pipeline": "two_step (Rehaul Stage 1b, under test)",
        "step": "base" if args.step == "base" else args.level,
        "model": args.model,
        "from": source,
        "commit": commit(),
        "attempt_limit": "per paragraph: 2 for the base, 1 for each version",
        "auto_explain": False,
    }
    two = TwoStep(Adapter(get_profiler(), chat_client(ollama_models.OLLAMA_URL)), args.model)
    done, failures = [], {}
    with (args.out_dir / "results.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for number, row in enumerate(rows, 1):
            print(f"[{number}/{len(rows)}] {row['id']} ...", end=" ", flush=True)
            started = time.monotonic()
            try:
                if args.step == "base":
                    result = two.base(row["source_text"], row["target_keywords"], row["keep_words"])
                else:
                    result = two.version(
                        row["text"], args.level, row["target_keywords"], row["keep_words"]
                    )
            except Exception as error:  # noqa: BLE001 - one passage must not stop the run
                failures[row["id"]] = f"{type(error).__name__}: {error}"
                print(f"FAILED {failures[row['id']]}")
                continue
            record = {k: row.get(k) for k in FIELDS} | {
                "base_text": row.get("text") if args.step == "version" else None,
                "text": result["text"],
                "step": result,
                "seconds": round(time.monotonic() - started, 1),
                "settings": settings,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            done.append(row["id"])
            print(f"{record['seconds']} s, failed paragraphs {result['failed_paragraphs']}")
    write_json(
        args.out_dir / "stress_full_audit.json",
        {"settings": settings, "results": done, "failures": failures},
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
