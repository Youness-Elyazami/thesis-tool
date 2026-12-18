"""Benchmark STAT's adaptation pipeline on a fixed corpus, outside the study database.

Each passage goes through the same code as the web UI: `Adapter.analyze` (profiler
diagnosis and the Diagnosis drawer of secondary senses and idioms), then
`Adapter.adapt` with every drawer item left on "auto" and the corpus keywords
protected. Progress is saved after every passage, so an interrupted run resumes
by skipping finished ids.

    .venv/Scripts/python scripts/run_benchmark.py --limit 2
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import ollama

from thesis_tool import ollama_models
from thesis_tool.adapter import (
    EXPERIMENTAL,
    EXPERIMENTAL_I_PLUS_1,
    instruction_leak,
    Adapter,
    AdapterError,
    Analysis,
    ItemTreatment,
    OllamaUnavailable,
    OpenAIChat,
)
from thesis_tool.app import CONDITION_TEXT, OLLAMA_TIMEOUT_S, _adaptation_record
from thesis_tool.profiler import (
    GRANULAR_LEVELS,
    WORDNET_LOCK,
    LexicalProfiler,
    _corpus,
    get_profiler,
)
from thesis_tool.storage import COLUMNS, _safe_cell

PROJECT_DIR = Path(__file__).resolve().parents[1]
PARTICIPANT = "BENCHMARK"
AUDIT_NAME = "benchmark_full_audit.json"
SUMMARY_NAME = "benchmark_summary.csv"
# Screen labels as in STAT's condition cards; the internal values are accepted too.
CONDITION_LABELS = {
    CONDITION_TEXT[value][0]: value for value in (EXPERIMENTAL, EXPERIMENTAL_I_PLUS_1)
}
EXTRA_COLUMNS = [
    "bench_id", "discipline", "target_keywords", "survived_keywords",
    "recovery_triggered", "detected_wsd_count", "detected_mwe_count",
    "comma_glosses_requested", "comma_glosses_detected", "leaked_instructions",
    "elapsed_ms",
]  # fmt: skip
# STAT's own columns first; `missing_keywords` is already one of them.
SUMMARY_COLUMNS = [*EXTRA_COLUMNS[:2], *COLUMNS, *EXTRA_COLUMNS[2:]]
RUN_SETTINGS = ("condition", "target_level", "model")


class NoModel:
    """Chat client that is never reachable: `analyze` keeps to the offline diagnosis.

    The model's opinion (discipline, summary, suggested keywords) is not needed for
    the benchmark, so profiling stays deterministic and costs no model call.
    """

    def chat(self, **_):
        raise ConnectionError("benchmark profiling runs without a model")


def chat_client(url: str):
    """The client STAT's web UI would use for this server."""
    if ollama_models.is_openai(url):
        return OpenAIChat(url, OLLAMA_TIMEOUT_S)
    return ollama.Client(host=url, timeout=OLLAMA_TIMEOUT_S, trust_env=False)


def condition_value(text: str) -> str:
    if text in CONDITION_LABELS.values():
        return text
    if text in CONDITION_LABELS:
        return CONDITION_LABELS[text]
    raise argparse.ArgumentTypeError(
        f"choose one of {', '.join(map(repr, CONDITION_LABELS))}"
    )


def mwe_lexname(phrase: str, definition: str) -> str:
    """WordNet domain of the idiom sense whose gloss the profiler reported."""
    if (wordnet := _corpus("wordnet")) is None:
        return ""
    with WORDNET_LOCK:
        for synset in wordnet.synsets(phrase.replace(" ", "_")):
            if synset.definition() == definition:
                return synset.lexname()
    return ""


def detected_items(profiler: LexicalProfiler, analysis: Analysis) -> list[dict]:
    """The Diagnosis drawer as the researcher sees it, with WordNet domains."""
    senses = {}
    for token, sense in profiler.contextual_senses(profiler.tokens(analysis.source_text)):
        senses.setdefault(token.lower_, sense)
    items = []
    for item in analysis.drawer_items:
        sense = senses.get(item.keyword) if item.kind == "Secondary sense" else None
        items.append(
            {
                "item": item.keyword,
                "kind": item.kind,
                "pos": item.pos,
                "cefr_level": item.level,
                "meaning": item.meaning,
                "synset": sense.synset if sense else None,
                "lexname": sense.lexname if sense else mwe_lexname(item.keyword, item.meaning),
                "opaque": item.opaque,
                "transparent": item.transparent,
                "treatment": "auto",
            }
        )
    return items


def run_passage(
    profiler: LexicalProfiler, adapter: Adapter, entry: dict, settings: dict
) -> dict:
    started = time.perf_counter()
    analysis = Adapter(profiler, NoModel()).analyze(entry["source_text"])
    items = detected_items(profiler, analysis)
    result = adapter.adapt(
        analysis.source_text,
        settings["target_level"],
        settings["condition"] == EXPERIMENTAL_I_PLUS_1,
        entry["target_keywords"],
        settings["condition"],
        settings["model"],
        [
            ItemTreatment(item=i["item"], treatment="auto", meaning=i["meaning"])
            for i in items
        ],
        auto_explain=settings.get("auto_explain", False),
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    present = [k for k in result.keywords if k.in_source]
    # Every drawer item is on "auto", so a requested gloss can only be a recovery.
    requested = list(
        dict.fromkeys(k for e in result.attempt_log for k in e.get("recovery_requested", []))
    )
    recovered = [k.keyword for k in present if k.glossed]
    record = _adaptation_record(result, PARTICIPANT)
    row = {
        "bench_id": entry["id"],
        "discipline": entry["discipline"],
        **record,
        "target_keywords": json.dumps(entry["target_keywords"], ensure_ascii=False),
        "survived_keywords": json.dumps(
            [k.keyword for k in present if k.survived], ensure_ascii=False
        ),
        "recovery_triggered": bool(requested),
        "detected_wsd_count": sum(i["kind"] == "Secondary sense" for i in items),
        "detected_mwe_count": sum(i["kind"] == "Idiom / MWE" for i in items),
        "comma_glosses_requested": len(requested),
        "comma_glosses_detected": len(result.comparison.glosses),
        "leaked_instructions": bool(
            instruction_leak(result.adapted_text, entry["source_text"])
        ),
        "elapsed_ms": elapsed_ms,
    }
    return {
        "id": entry["id"],
        "discipline": entry["discipline"],
        "source_text": result.source_text,
        "adapted_text": result.adapted_text,
        "target_keywords": entry["target_keywords"],
        "expected_polysemes_or_idioms": entry.get("expected_polysemes_or_idioms", []),
        "before_profile": analysis.diagnosis.model_dump(),
        "after_profile": profiler.diagnose(result.adapted_text).model_dump(),
        "detected_wsd_and_mwe_items": items,
        "keyword_verification": {
            "keywords": [k.model_dump() for k in result.keywords],
            "missing": result.missing_keywords,
            "recovery_requested": requested,
            "recovered_with_gloss": recovered,
            "glosses_detected": result.comparison.glosses,
            "attempt_log": result.attempt_log,
        },
        "remaining_above_target_words": result.above_target,
        "warnings": result.warnings,
        "adaptation": result.model_dump(
            exclude={
                "source_text", "adapted_text", "keywords", "warnings", "above_target",
                "attempt_log",
            }
        ),
        "summary_row": row,
    }


def write_atomic(path: Path, write) -> None:
    """Write to a sibling file, then swap it in: an interruption never truncates."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        write(handle)
    os.replace(temporary, path)


def save(out_dir: Path, audit: dict) -> None:
    write_atomic(
        out_dir / AUDIT_NAME,
        lambda f: json.dump(audit, f, ensure_ascii=False, indent=2),
    )

    def summary(handle) -> None:
        writer = csv.DictWriter(handle, SUMMARY_COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        for result in audit["results"]:
            writer.writerow(
                {k: _safe_cell(v) for k, v in result["summary_row"].items()}
            )

    write_atomic(out_dir / SUMMARY_NAME, summary)


def load_audit(path: Path, settings: dict) -> dict:
    if not path.exists():
        return {"settings": settings, "results": [], "failures": {}}
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["settings"] != settings:
        raise SystemExit(
            f"{path} holds a run with {audit['settings']}; pass another --out-dir "
            "to benchmark different settings."
        )
    return audit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--corpus", type=Path, default=PROJECT_DIR / "benchmarks" / "b2_benchmark_50.json"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_DIR / "benchmarks" / "results"
    )
    parser.add_argument(
        "--condition", type=condition_value, default="Experimental without i+1"
    )
    parser.add_argument("--target-level", default="A2+", choices=GRANULAR_LEVELS)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument(
        "--limit", type=int, help="only the first N passages of the corpus"
    )
    parser.add_argument(
        "--ids", help="only these comma-separated ids, e.g. BENCH-01,BENCH-06"
    )
    parser.add_argument(
        "--auto-explain", action="store_true",
        help="explain restored keywords automatically (off by default, as in STAT)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        corpus = [entry for entry in corpus if entry["id"] in wanted]
    corpus = corpus[: args.limit]
    settings = {
        "condition": args.condition,
        "target_level": args.target_level,
        "model": args.model,
        "corpus": args.corpus.name,
        "auto_explain": args.auto_explain,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit = load_audit(args.out_dir / AUDIT_NAME, settings)
    done = {result["id"] for result in audit["results"]}
    profiler = get_profiler()
    adapter = Adapter(profiler, chat_client(ollama_models.OLLAMA_URL))
    pending = [entry for entry in corpus if entry["id"] not in done]
    print(f"{len(corpus) - len(pending)} of {len(corpus)} passages already done.")
    for number, entry in enumerate(pending, 1):
        print(f"[{number}/{len(pending)}] {entry['id']} {entry['discipline']} ...", end=" ")
        sys.stdout.flush()
        try:
            result = run_passage(profiler, adapter, entry, settings)
        except OllamaUnavailable as error:
            save(args.out_dir, audit)
            print(f"stopped: {error}")
            return 2
        except (AdapterError, ValueError) as error:
            audit["failures"][entry["id"]] = str(error)
            save(args.out_dir, audit)
            print(f"failed: {error}")
            continue
        audit["failures"].pop(entry["id"], None)
        audit["results"].append(result)
        audit["results"].sort(key=lambda r: r["id"])
        save(args.out_dir, audit)
        row = result["summary_row"]
        print(
            f"{row['source_level']} -> {row['adapted_level']}, "
            f"missing {row['missing_keywords']}, {row['elapsed_ms']} ms"
        )
    print(f"Saved {args.out_dir / SUMMARY_NAME} and {args.out_dir / AUDIT_NAME}.")
    return 1 if audit["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
