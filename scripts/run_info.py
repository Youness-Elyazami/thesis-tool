"""Write RUN_INFO.json for a finished benchmark folder, as CLAUDE.md requires.

Records the server ("local"), operating system ("Windows 11"), commit, Ollama
version (/api/version), model digest and quantisation (/api/tags), model options,
the date and the GPU/CPU split from `ollama ps` (run it while the model is loaded).
Refuses to overwrite an existing RUN_INFO.json.

    uv run python scripts/run_info.py benchmarks/results/s3_check_15 --note "..."
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from run_benchmark import PROJECT_DIR
from thesis_tool.adapter import KEEP_ALIVE, MAX_ATTEMPTS, OPTIONS
from thesis_tool.experiments import Experiments

OLLAMA = "http://127.0.0.1:11434"  # this computer only: the server must be "local"


def _get(path: str) -> dict:
    with urllib.request.urlopen(OLLAMA + path, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    target = args.folder / "RUN_INFO.json"
    if target.exists():
        raise SystemExit(f"{target} exists; it is never overwritten.")
    audit = json.loads((args.folder / "stress_full_audit.json").read_text(encoding="utf-8"))
    settings = audit["settings"]
    model = next(m for m in _get("/api/tags")["models"] if m["name"] == settings["model"])
    ps = [line for line in _run("ollama", "ps").splitlines() if line.startswith(model["name"])]
    split = next(
        (part.strip() for part in ps[0].split("  ") if "GPU" in part or "CPU" in part), None
    ) if ps else None  # fmt: skip
    info = {
        "commit_recorded_by_runner": settings.get("commit"),
        "head_when_info_written": _run("git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"),
        "note": args.note,
        "settings": settings,
        "passages_done": len(audit["results"]),
        "failures": sorted(audit["failures"]),
        "ollama_version": _get("/api/version")["version"],
        "model": model["name"],
        "model_digest": model["digest"],
        "model_quantization": model.get("details", {}).get("quantization_level"),
        "model_options": OPTIONS | {
            "num_predict": "max(256, 2.5 x source words)", "keep_alive": KEEP_ALIVE,
            "think": False,
        },  # fmt: skip
        "max_attempts": MAX_ATTEMPTS,
        # Rehaul Stage 1 switches; runs before Stage 1 had none, so all were off.
        "switches": settings.get("switches", Experiments().switches()),
        "version": settings.get("version"),
        "gpu_cpu_split": split,
        "ollama_ps": ps[0] if ps else None,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "operating_system": "Windows 11",
        "server": "local",
        "hardware": "RTX 3070, 16 GB RAM",
    }
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
