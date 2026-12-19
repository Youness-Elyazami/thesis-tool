"""Rehaul Stage 0, Part D: time Step 1 and Step 2 from a cold start, three times.

Runs STAT's own app (create_app, in process; any STAT server on port 8765 is left
alone) on a temporary copy of data/study_records.db, which is opened read-only
for the copy. Before each run every loaded model is unloaded (keep_alive 0) and the
script waits until /api/ps is empty, so each run starts cold. Each run sends the
invented Part A passage through Step 1 (/analyze) and Step 2 (/adapt, qwen3.5:9b,
"Experimental without i+1", target A2) and records the wall time of each step and
what /api/ps shows after it (model, size, size_vram, share on the GPU).

    uv run python scripts/check_model_switch.py --out-dir benchmarks/results/rehaul_d_before
"""

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from check_format import source_text

PROJECT_DIR = Path(__file__).resolve().parents[1]
OLLAMA = "http://127.0.0.1:11434"  # this computer only
STUDY_DB = PROJECT_DIR / "data" / "study_records.db"
STEP2_MODEL = "qwen3.5:9b"


def _call(path: str, body: dict | None = None, timeout: float = 300) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(OLLAMA + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def loaded() -> list[dict]:
    """Each loaded model with its size, size_vram and share on the GPU."""
    return [
        {"model": m.get("name"), "size": m.get("size"), "size_vram": m.get("size_vram"),
         "gpu_share": round(m["size_vram"] / m["size"], 4) if m.get("size") else None}
        for m in _call("/api/ps").get("models", [])
    ]  # fmt: skip


def unload_all() -> float:
    """Unload every model; seconds until /api/ps is empty."""
    started = time.perf_counter()
    for model in loaded():
        _call("/api/generate", {"model": model["model"], "keep_alive": 0})
    while loaded():
        time.sleep(0.5)
    return round(time.perf_counter() - started, 2)


def temporary_db(folder: Path) -> Path:
    """A copy of the study log, read through a read-only, immutable connection."""
    copy = folder / "study_records_copy.db"
    if STUDY_DB.exists():
        source = sqlite3.connect(f"file:{STUDY_DB.as_posix()}?mode=ro&immutable=1", uri=True)
        target = sqlite3.connect(copy)
        with target:
            source.backup(target)
        source.close()
        target.close()
    return copy


def run_once(client, store_path: Path) -> dict:
    record = {"unload_seconds": unload_all()}
    started = time.perf_counter()
    step1 = client.post("/analyze", data={"text": source_text()})
    record["step1_seconds"] = round(time.perf_counter() - started, 2)
    record["step1_status"] = step1.status_code
    record["after_step1"] = loaded()
    started = time.perf_counter()
    step2 = client.post("/adapt", data={
        "source_text": source_text(), "target_level": "A2", "protected_keywords": "",
        "participant_id": "timing_check", "condition_group": "experimental_without_i_plus_1",
        "model": STEP2_MODEL,
    })  # fmt: skip
    record["step2_seconds"] = round(time.perf_counter() - started, 2)
    record["step2_status"] = step2.status_code
    record["after_step2"] = loaded()
    db = sqlite3.connect(store_path)
    db.row_factory = sqlite3.Row
    row = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 1").fetchone()
    db.close()
    record["generation_latency_ms"] = row["generation_latency_ms"]
    record["attempts"] = row["attempts"]
    if "attempt_records" in row.keys() and row["attempt_records"]:
        record["attempt_records"] = json.loads(row["attempt_records"])
    return record


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(PROJECT_DIR), *args], capture_output=True,
                          text=True, encoding="utf-8")  # fmt: skip
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists; result folders are never overwritten.")
    from fastapi.testclient import TestClient

    from thesis_tool.adapter import OPTIONS
    from thesis_tool.app import create_app

    args.out_dir.mkdir(parents=True)
    scratch = Path(tempfile.mkdtemp(prefix="stat_d_"))
    try:
        store_path = temporary_db(scratch)
        runs = []
        with TestClient(create_app(db_path=store_path), client=("127.0.0.1", 50000)) as client:
            for number in range(1, args.runs + 1):
                runs.append({"run": number, **run_once(client, store_path)})
                last = runs[-1]
                print(f"run {number}: step 1 {last['step1_seconds']} s "
                      f"{[(m['model'], m['gpu_share']) for m in last['after_step1']]}; "
                      f"step 2 {last['step2_seconds']} s "
                      f"{[(m['model'], m['gpu_share']) for m in last['after_step2']]}",
                      flush=True)  # fmt: skip
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    model = next(m for m in _call("/api/tags")["models"] if m["name"] == STEP2_MODEL)
    info = {
        "server": "local", "operating_system": "Windows 11",
        "hardware": "RTX 3070, 16 GB RAM", "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "ollama_version": _call("/api/version")["version"], "model": STEP2_MODEL,
        "model_digest": model["digest"], "model_options": OPTIONS,
        "gpu_cpu_split": [(m["model"], m["gpu_share"]) for m in runs[-1]["after_step2"]],
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Rehaul Stage 0 Part D timing on a temporary copy of the study log; "
                "every run starts with no model loaded.",
    }  # fmt: skip
    for name, data in (("runs.json", runs), ("RUN_INFO.json", info)):
        with (args.out_dir / name).open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
