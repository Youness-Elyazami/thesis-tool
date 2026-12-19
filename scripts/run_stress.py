"""Stress-test STAT's adaptation pipeline on a passages file (default: the 100-passage B2 corpus).

Runs each passage through `run_benchmark.run_passage` (the same `Adapter.analyze`
then `Adapter.adapt` path as the web UI) and flushes every result as soon as it is
done: one line appended to results.jsonl and an atomic rewrite of the running
stress_full_audit.json. An interrupted run resumes by skipping finished ids.

Any JSON file {"passages": [{"id", "source_text", "target_keywords", ...}]} works;
"discipline" and "keywords" are optional. Each result also holds the descriptive
measures (adaptation.measures), the target-word counts of source and adapted text
("exposure"), the auto-explain setting, the two text file IDs and every model
attempt of every block ("attempts": block composite and level, hard words, missing
keywords, meaning losses, and which attempt won) and every prompt sent to the
model ("prompts": the prompt and any retry message, with their lengths in words and
characters). Recording only observes the adapter; generation and ranking are
unchanged.

    .venv/Scripts/python scripts/run_stress.py
    uv run python scripts/run_stress.py --limit 15 --out-dir benchmarks/results/baseline_15 \
        --condition "Experimental i+1" --target-level A2 --model qwen3.5:9b
"""

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from run_benchmark import (
    PROJECT_DIR,
    chat_client,
    condition_value,
    run_passage,
    write_atomic,
)
from thesis_tool import ollama_models
from thesis_tool.adapter import Adapter, OllamaUnavailable
from thesis_tool.experiments import VERSIONS, Experiments
from thesis_tool.meaning_checks import LOSS_KINDS
from thesis_tool.profiler import get_profiler
from thesis_tool.storage import text_file_id

AUDIT_NAME = "stress_full_audit.json"
JSONL_NAME = "results.jsonl"


def commit() -> str:
    run = subprocess.run(
        ["git", "-C", str(PROJECT_DIR), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    return run.stdout.strip()


def watch_attempts(adapter: Adapter) -> list[list]:
    """Record every checked attempt, block by block, as the adapter makes it.

    Wraps the instance's `_rewrite` (one call per block) and `_verify` (one call per
    usable model reply, giving that attempt's candidate). The wrappers return what
    they receive, so nothing the adapter does or chooses changes.
    """
    blocks: list[list] = []
    rewrite, verify = adapter._rewrite, adapter._verify

    def rewrite_block(*args, **kwargs):
        blocks.append([])
        return rewrite(*args, **kwargs)

    def verify_attempt(*args, **kwargs):
        checked = verify(*args, **kwargs)
        blocks[-1].append(checked)
        return checked

    adapter._rewrite, adapter._verify = rewrite_block, verify_attempt
    return blocks


RETRY_MARKER = "\nCorrect your previous rewrite:"


class _RecordingClient:
    """The adapter's chat client, keeping each raw reply on the latest prompt record."""

    def __init__(self, client, prompts: list[dict]) -> None:
        self._client, self._prompts = client, prompts

    def chat(self, **kwargs):
        response = self._client.chat(**kwargs)
        if self._prompts:
            self._prompts[-1]["reply"] = response["message"]["content"]
        return response

    def __getattr__(self, name):  # load, unload and ps, where the client has them
        return getattr(self._client, name)


def watch_prompts(adapter: Adapter) -> list[dict]:
    """Record every prompt the adapter sends to the model, as it sends it, and the
    model's raw reply ("reply", before any parsing or paragraph repair).

    Wraps the instance's `_ask` and returns what it returns. A rewrite prompt is split
    into the prompt itself and the retry message appended to it ("" on a first try).
    A correction sent as a conversation (Rehaul Stage 1, E1) records the original
    prompt, the correction as its retry, and the draft shown as the model's turn.
    """
    prompts: list[dict] = []
    ask = adapter._ask
    adapter._client = _RecordingClient(adapter._client, prompts)

    def ask_model(system, prompt, schema, *args, **kwargs):
        history = args[2] if len(args) > 2 else kwargs.get("history", ())
        if history:
            base, retry, draft = history[0]["content"], prompt, history[1]["content"]
        else:
            base, marker, retry = prompt.partition(RETRY_MARKER)
            retry, draft = (marker + retry).strip(), None
        kind = "rewrite" if base.startswith("Rewrite the source text.") else schema.__name__
        prompts.append({
            "kind": kind, "prompt": base, "words": len(base.split()), "chars": len(base),
            "retry": retry, "retry_words": len(retry.split()), "retry_chars": len(retry),
            "draft": draft, "reply": None,
        })  # fmt: skip
        return ask(system, prompt, schema, *args, **kwargs)

    adapter._ask = ask_model
    return prompts


def attempt_rows(profiler, blocks: list[list], attempt_log: list[dict]) -> list[dict]:
    """One row per checked attempt, with whether it won as the adapter logged it.

    Only attempts that produced a candidate carry "won"; an invalid reply, a timed
    out call or a stop at the text's time limit has none and gets no row.
    """
    rows = []
    for number, candidates in enumerate(blocks, 1):
        logged = [e for e in attempt_log if e["block"] == number and "won" in e]
        for candidate, entry in zip(candidates, logged):
            measured = profiler.diagnose(candidate.text)
            rows.append({
                "block": number,
                "attempt": entry["attempt"],
                "block_composite": measured.composite_score,
                "block_level": measured.overall_level,
                "hard_words": len(candidate.above),
                "missing_keywords": len(candidate.missing),
                **{
                    f"{kind}_losses": sum(loss.kind == kind for loss in candidate.losses)
                    for kind in LOSS_KINDS
                },
                "failed_checks": sorted(candidate.failures),
                "won": entry["won"],
            })  # fmt: skip
    return rows


def extras(result: dict, settings: dict) -> dict:
    """Exposure counts, the auto-explain setting and the text file IDs of a result."""
    measures = result["adaptation"].get("measures", {})
    return {
        "exposure": {
            "source": measures.get("source_target_counts"),
            "adapted": measures.get("adapted_target_counts"),
        },
        "auto_explain": settings["auto_explain"],
        "source_text_file_id": text_file_id(result["source_text"]),
        "final_text_file_id": text_file_id(result["adapted_text"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus", type=Path, default=PROJECT_DIR / "benchmarks" / "data" / "b2_stress_100.json"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_DIR / "benchmarks" / "results" / "stress_v13_100"
    )
    parser.add_argument("--condition", type=condition_value, default="Experimental i+1")
    parser.add_argument("--target-level", default="A2+")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument(
        "--limit", type=int, help="only the first N passages of the corpus, in corpus order"
    )
    parser.add_argument(
        "--auto-explain", action="store_true",
        help="explain restored keywords automatically (off by default, as in STAT)",
    )
    parser.add_argument(
        "--version", choices=sorted(VERSIONS),
        help="Rehaul Stage 1: turn on the switches of one version (default E0, all off)",
    )
    parser.add_argument(
        "--switch", action="append", default=[], choices=sorted(Experiments().switches()),
        help="Rehaul Stage 1: turn on one switch; may be repeated",
    )
    args = parser.parse_args(argv)
    on = VERSIONS[args.version or "E0"].switches() | dict.fromkeys(args.switch, True)
    experiments = Experiments(**on)

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    settings = {
        "condition": args.condition, "target_level": args.target_level,
        "model": args.model, "corpus": args.corpus.name, "commit": commit(),
        "auto_explain": args.auto_explain, "switches": experiments.switches(),
    }  # fmt: skip
    if args.version:
        settings["version"] = args.version
    if args.limit is not None:  # older runs have no limit key, so they still resume
        settings["limit"] = args.limit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path, jsonl_path = args.out_dir / AUDIT_NAME, args.out_dir / JSONL_NAME
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["settings"] != settings:
            raise SystemExit(f"{audit_path} holds a run with {audit['settings']}.")
    else:
        audit = {"settings": settings, "results": [], "failures": {}}
    done = {r["id"] for r in audit["results"]}
    profiler = get_profiler()
    adapter = Adapter(profiler, chat_client(ollama_models.OLLAMA_URL), experiments=experiments)
    blocks = watch_attempts(adapter)
    prompts = watch_prompts(adapter)
    passages = [{"discipline": "", "keywords": [], **p} for p in corpus["passages"][: args.limit]]
    pending = [p for p in passages if p["id"] not in done]
    print(f"{len(done)} done, {len(pending)} to run at commit {settings['commit']}.")
    for number, passage in enumerate(pending, 1):
        print(f"[{number}/{len(pending)}] {passage['id']} ...", end=" ", flush=True)
        started = time.perf_counter()
        blocks.clear()
        prompts.clear()
        try:
            result = run_passage(profiler, adapter, passage, settings)
        except OllamaUnavailable as error:
            print(f"stopped: {error}")
            return 2
        except Exception as error:  # a crash is a finding: record it and go on
            audit["failures"][passage["id"]] = {
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            }
            write_atomic(audit_path, lambda f: json.dump(audit, f, ensure_ascii=False, indent=2))
            print(f"failed: {error}")
            continue
        result["keyword_meta"] = passage["keywords"]
        result["settings"] = settings
        result |= extras(result, settings)
        result["attempts"] = attempt_rows(
            profiler, blocks, result["keyword_verification"]["attempt_log"]
        )
        result["prompts"] = list(prompts)
        with jsonl_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
        audit["failures"].pop(passage["id"], None)
        audit["results"].append(result)
        write_atomic(audit_path, lambda f: json.dump(audit, f, ensure_ascii=False, indent=2))
        row = result["summary_row"]
        print(
            f"{row['source_level']} -> {row['adapted_level']}, missing "
            f"{row['missing_keywords']}, {row['elapsed_ms']} ms", flush=True,
        )  # fmt: skip
    return 1 if audit["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
