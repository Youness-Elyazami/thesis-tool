"""Rehaul Stage 0, Part E.6: does a call stopped at its limit really stop in Ollama?

With the model loaded, a long generation (num_predict 1500) is sent through STAT's
own client (OllamaChat) with a 3-second limit, so it is cut off. A short request
(num_predict 16) follows at once. If Ollama kept generating the first reply, the
second would wait behind it for roughly 1500 tokens at about 50 tokens per second
(~30 s); if the stop reached Ollama, it starts at once. A baseline short request
with nothing before it is timed for comparison. Repeated three times.

    uv run python scripts/check_stop.py --out-dir benchmarks/results/rehaul_e_stop_check
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from check_model_switch import _call, git, loaded

OLLAMA = "http://127.0.0.1:11434"  # this computer only
MODEL = "qwen3.5:9b"
LONG = "Write a long, detailed story about a lighthouse keeper, at least 1200 words."
SHORT = "Say hello."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists; result folders are never overwritten.")
    from thesis_tool.adapter import KEEP_ALIVE, LOAD_LIMIT_S, OPTIONS, OllamaChat

    chat = OllamaChat(OLLAMA, 600)
    chat.load(MODEL, LOAD_LIMIT_S)

    def ask(prompt: str, predict: int, timeout: float) -> dict:
        started = time.perf_counter()
        try:
            reply = chat.chat(
                model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
                options=OPTIONS | {"num_predict": predict}, keep_alive=KEEP_ALIVE,
                timeout=timeout,
            )  # fmt: skip
            outcome = {k: reply.get(k) for k in ("done_reason", "eval_count",
                                                  "prompt_eval_duration", "total_duration")}
        except TimeoutError as error:
            outcome = {"timed_out": str(error)}
        return outcome | {"wall_seconds": round(time.perf_counter() - started, 2)}  # fmt: skip

    rounds = []
    for number in range(1, 4):
        baseline = ask(SHORT, 16, 120)
        cut = ask(LONG, 1500, 3)
        after = ask(SHORT, 16, 120)
        rounds.append({"round": number, "baseline_short": baseline, "cut_long": cut,
                       "short_right_after": after})  # fmt: skip
        print(f"round {number}: baseline {baseline['wall_seconds']} s, long cut after "
              f"{cut['wall_seconds']} s ({'timed out' if 'timed_out' in cut else 'finished'}), "
              f"short right after {after['wall_seconds']} s", flush=True)  # fmt: skip
    result = {
        "rounds": rounds,
        "stopped_in_ollama": all(
            "timed_out" in r["cut_long"]
            and r["short_right_after"]["wall_seconds"] < r["baseline_short"]["wall_seconds"] + 5
            for r in rounds
        ),
        "rule": "stopped if every short request right after a cut-off call took less than "
                "its baseline + 5 s (a generation left running would add ~30 s)",
    }  # fmt: skip
    model = next(m for m in _call("/api/tags")["models"] if m["name"] == MODEL)
    info = {
        "server": "local", "operating_system": "Windows 11",
        "hardware": "RTX 3070, 16 GB RAM", "commit": git("rev-parse", "HEAD"),
        "ollama_version": _call("/api/version")["version"], "model": MODEL,
        "model_digest": model["digest"], "model_options": OPTIONS,
        "gpu_cpu_split": [(m["model"], m["gpu_share"]) for m in loaded()],
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Rehaul Stage 0 Part E.6: a call stopped at its limit must not delay the next.",
    }  # fmt: skip
    args.out_dir.mkdir(parents=True)
    for name, data in (("stop_check.json", result), ("RUN_INFO.json", info)):
        with (args.out_dir / name).open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps({"stopped_in_ollama": result["stopped_in_ollama"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
