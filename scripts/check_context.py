"""Rehaul Stage 0, Part D.3: does num_ctx 4096 change the first reply or the GPU share?

For three benchmark passages that are not among the 12 baseline passages, STAT's
first rewriting request (block 1, "Experimental without i+1", target A2, the
passage's target keywords, qwen3.5:9b) is captured from the adapter without a model
call, then sent to Ollama unchanged except for num_ctx. Each size starts cold. The
script records each reply, done_reason, generation speed and the model's share on
the GPU, and whether the replies at the different sizes are identical.

    uv run python scripts/check_context.py --out-dir benchmarks/results/rehaul_d_context
    uv run python scripts/check_context.py --out-dir ... --sizes 2048 3072 4096
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from check_model_switch import _call, git, loaded, unload_all

PROJECT_DIR = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_DIR / "benchmarks" / "b2_benchmark_50.json"
BASELINE = PROJECT_DIR / "benchmarks" / "data" / "rehaul_baseline_ids.json"
MODEL = "qwen3.5:9b"


class Captured(Exception):
    """Raised by the capturing client once it holds the first request."""


class Capture:
    def __init__(self):
        self.request = None

    def chat(self, **kwargs):
        self.request = kwargs
        raise Captured


def first_request(profiler, passage: dict) -> dict:
    from thesis_tool.adapter import Adapter

    capture = Capture()
    try:
        Adapter(profiler, capture).adapt(
            passage["source_text"], "A2", False, list(passage.get("target_keywords", [])),
            "experimental_without_i_plus_1", model=MODEL,
        )  # fmt: skip
    except Captured:
        return capture.request
    raise SystemExit(f"{passage['id']}: the adapter made no model request.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists; result folders are never overwritten.")
    from thesis_tool.profiler import get_profiler

    baseline = set(json.loads(BASELINE.read_text(encoding="utf-8"))["ids"])
    passages = [p for p in sorted(json.loads(CORPUS.read_text(encoding="utf-8")),
                                  key=lambda p: p["id"]) if p["id"] not in baseline]
    passages = passages[: args.count]  # fmt: skip
    profiler = get_profiler()
    requests = {p["id"]: first_request(profiler, p) for p in passages}
    args.out_dir.mkdir(parents=True)
    rows = []
    for size in args.sizes:
        unload_all()
        for passage_id, request in requests.items():
            body = {
                "model": request["model"], "messages": request["messages"],
                "stream": False, "think": False, "format": request["format"],
                "options": request["options"] | {"num_ctx": size},
                "keep_alive": request.get("keep_alive", "15m"),
            }  # fmt: skip
            reply = _call("/api/chat", body, timeout=600)
            shares = [m for m in loaded() if m["model"] == MODEL]
            rows.append({
                "passage": passage_id, "num_ctx": size,
                "content": reply["message"]["content"],
                **{k: reply.get(k) for k in ("done_reason", "prompt_eval_count", "eval_count",
                                            "load_duration", "prompt_eval_duration",
                                            "eval_duration", "total_duration")},
                "tokens_per_s": round(reply["eval_count"] / (reply["eval_duration"] / 1e9), 2),
                "gpu_share": shares[0]["gpu_share"] if shares else None,
                "size_bytes": shares[0]["size"] if shares else None,
            })  # fmt: skip
            print(f"{passage_id} num_ctx {size}: {rows[-1]['done_reason']}, "
                  f"{rows[-1]['tokens_per_s']} tok/s, GPU {rows[-1]['gpu_share']}", flush=True)
    identical = {
        pid: len({r["content"] for r in rows if r["passage"] == pid}) == 1 for pid in requests
    }
    summary = {"passages": list(requests), "sizes": args.sizes, "identical_first_reply": identical,
               "rows": rows}  # fmt: skip
    model = next(m for m in _call("/api/tags")["models"] if m["name"] == MODEL)
    info = {
        "server": "local", "operating_system": "Windows 11",
        "hardware": "RTX 3070, 16 GB RAM", "commit": git("rev-parse", "HEAD"),
        "ollama_version": _call("/api/version")["version"], "model": MODEL,
        "model_digest": model["digest"],
        "model_options": requests[next(iter(requests))]["options"] | {"num_ctx": args.sizes},
        "gpu_cpu_split": {str(s): sorted({r["gpu_share"] for r in rows if r["num_ctx"] == s})
                          for s in args.sizes},
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Rehaul Stage 0 Part D.3 context-size check; first replies only.",
    }  # fmt: skip
    for name, data in (("context_check.json", summary), ("RUN_INFO.json", info)):
        with (args.out_dir / name).open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(identical, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
