"""Rehaul Stage 0, Part A: does qwen3.5:9b keep a keyed reply format at real size?

Three reply formats, each with STAT's real system prompt and A2 rewriting prompt:

    F0  {"adapted_text": "..."}                       (what STAT uses now)
    F1  one required key per paragraph, p0 to p4      (source shown with the labels)
    F2  one required key per sentence, inside each paragraph key

Each format runs with seeds 42 to 46. Each run has two turns: the rewrite, then a
correction turn that sends the model's own draft back as the assistant message and
asks it to change two named sentences and return the whole object (30 calls).

The passage below is invented (B2, 5 paragraphs of 2, 2, 3, 3 and 4 sentences).
Every sentence holds one name or number that occurs nowhere else, so code can see
under which key each sentence's content ended up.

Nothing here makes a study text: other seeds are allowed for this check only.

    uv run python scripts/check_format.py --out-dir benchmarks/results/rehaul_a_format_check
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
OLLAMA = "http://127.0.0.1:11434"  # this computer only
MODEL = "qwen3.5:9b"
SEEDS = (42, 43, 44, 45, 46)
NUM_CTX = 4096
KEY_ALLOWANCE = 8  # tokens added to num_predict per JSON key in F1 and F2
PLACEMENT_SHARE = 0.95  # surviving markers that must sit under the right key

# (sentence, marker): the marker is the one name or number unique to that sentence.
PASSAGE = (
    (
        ("When the harbour town of Kestrelby lost its fishing fleet, few residents "
         "expected the old lighthouse to lead its recovery.", "Kestrelby"),
        ("Built in 1873, the tower had been abandoned for decades and was "
         "crumbling into the sea.", "1873"),
    ),
    (
        ("The turning point came when Miriam Ashdown, a retired engineer, persuaded the "
         "council to commission a structural survey instead of demolishing "
         "it.", "Ashdown"),
        ("Although the cost seemed overwhelming, 380 volunteers signed up "
         "within a month to help with fundraising and restoration.", "380"),
    ),
    (
        ("Local businesses contributed materials, and a carpenter named Tobias Wren "
         "donated hundreds of hours to rebuilding the wooden staircase.", "Wren"),
        ("Meanwhile, pupils from Pelham Academy interviewed elderly residents and "
         "recorded their memories of the former keepers.", "Pelham"),
        ("These recordings were broadcast on a regional radio station, attracting "
         "donations from as far away as Brisbane.", "Brisbane"),
    ),
    (
        ("By 2019, the exterior had been restored, although the interior still required "
         "considerable investment.", "2019"),
        ("Rather than seeking a single wealthy sponsor, the organisers let supporters "
         "adopt one of the 96 steps for a modest annual fee.",
         "96"),
        ("The idea proved remarkably popular, and a journalist from the Northern Courier "
         "called it a model for other struggling towns.", "Courier"),
    ),
    (
        ("Today the lighthouse operates as a small museum that has welcomed visitors "
         "from 31 countries.", "31"),
        ("Its success has encouraged the town to campaign for reopening the railway line "
         "to Dunmore, which closed during the decline.", "Dunmore"),
        ("Critics such as the economist Priya Raman argue that tourism cannot fully "
         "replace the stable employment that fishing once provided.", "Raman"),
        ("Nevertheless, most residents agree that the restoration has revived a "
         "pride that had been missing since 1987.", "1987"),
    ),
)
# The correction turn names these two sentences by their unique marker.
CORRECTED = ("Ashdown", "Raman")
CORRECTION = (
    "Correct your previous rewrite: make the sentence that mentions {0} and the "
    "sentence that mentions {1} simpler, with shorter and more common words. Keep "
    "everything else as it is. Return the whole JSON object again."
)
FORMATS = ("F0", "F1", "F2")
# A2 rewrites often spell numbers out ("eighteen seventy three"): the content is
# still there, so a spelled-out number counts as the marker.
SPELLED = {
    "1873": r"eighteen[- ]seventy[- ]three",
    "380": r"three hundred (?:and )?eighty",
    "2019": r"two thousand (?:and )?nineteen|twenty[- ]nineteen",
    "96": r"ninety[- ]six",
    "31": r"thirty[- ]one",
    "1987": r"nineteen[- ]eighty[- ]seven",
}


def marker_pattern(marker: str) -> re.Pattern:
    forms = [re.escape(marker), *([SPELLED[marker]] if marker in SPELLED else [])]
    return re.compile(rf"(?<![\w-])(?:{'|'.join(forms)})(?![\w-])", re.IGNORECASE)


def source_text() -> str:
    return "\n\n".join(" ".join(s for s, _ in paragraph) for paragraph in PASSAGE)


def labelled_source(fmt: str) -> str:
    """The source as the prompt shows it: plain for F0, labelled for F1 and F2."""
    if fmt == "F0":
        return source_text()
    if fmt == "F1":
        return "\n\n".join(
            f"p{i}: " + " ".join(s for s, _ in paragraph)
            for i, paragraph in enumerate(PASSAGE)
        )
    return "\n\n".join(
        f"p{i}:\n" + "\n".join(f"s{j}: {s}" for j, (s, _) in enumerate(paragraph))
        for i, paragraph in enumerate(PASSAGE)
    )


def schema(fmt: str) -> dict:
    """The JSON schema sent as Ollama's `format`: every key required, no others."""

    def strict(properties: dict) -> dict:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    if fmt == "F0":
        return strict({"adapted_text": {"type": "string"}})
    if fmt == "F1":
        return strict({f"p{i}": {"type": "string"} for i in range(len(PASSAGE))})
    return strict({
        f"p{i}": strict({f"s{j}": {"type": "string"} for j in range(len(paragraph))})
        for i, paragraph in enumerate(PASSAGE)
    })  # fmt: skip


def key_count(fmt: str) -> int:
    if fmt == "F0":
        return 1
    if fmt == "F1":
        return len(PASSAGE)
    return len(PASSAGE) + sum(len(paragraph) for paragraph in PASSAGE)


def example(fmt: str) -> str:
    """The system prompt's format example, in the format being tested."""
    if fmt == "F0":
        return ('Input: <source>The bus was late.</source>\n'
                'JSON Output: {"adapted_text": "The bus did not arrive on time."}')
    if fmt == "F1":
        return ('Input: <source>p0: The bus was late.</source>\n'
                'JSON Output: {"p0": "The bus did not arrive on time."}')
    return ('Input: <source>p0:\ns0: The bus was late.</source>\n'
            'JSON Output: {"p0": {"s0": "The bus did not arrive on time."}}')


def system_prompt(fmt: str, real: str, real_example: str) -> str:
    """STAT's REWRITE_SYSTEM_PROMPT with only its example swapped for this format."""
    if real_example not in real:
        raise SystemExit("STAT's system prompt no longer holds the expected example.")
    return real.replace(real_example, example(fmt))


def placements(fmt: str, reply: dict | None):
    """Per marker: "right", "misplaced" or "missing".

    F2 is judged by sentence key; F1 and F0 by paragraph (F0's paragraphs are its
    parts after STAT's own paragraph-break restoration). Also returns F2's
    paragraph-level verdicts.
    """
    if reply is None:
        return {}, {}
    if fmt == "F0":
        text = reply.get("adapted_text", "") if isinstance(reply, dict) else ""
        # STAT restores the source's paragraph breaks before any check.
        from thesis_tool.adapter import _restore_breaks

        parts = re.split(r"\n\s*\n", _restore_breaks(source_text(), text))
        places = {(i,): part for i, part in enumerate(parts)}
    elif fmt == "F1":
        places = {(int(k[1:]),): v for k, v in reply.items()
                  if re.fullmatch(r"p\d+", k) and isinstance(v, str)}  # fmt: skip
    else:
        places = {
            (int(p[1:]), int(s[1:])): v
            for p, inner in reply.items() if re.fullmatch(r"p\d+", p) and isinstance(inner, dict)
            for s, v in inner.items() if re.fullmatch(r"s\d+", s) and isinstance(v, str)
        }  # fmt: skip
    verdicts, paragraph_verdicts = {}, {}
    for i, paragraph in enumerate(PASSAGE):
        for j, (_, marker) in enumerate(paragraph):
            pattern = marker_pattern(marker)
            hits = [where for where, value in places.items() if pattern.search(value)]
            expected = (i,) if fmt != "F2" else (i, j)
            verdicts[marker] = (
                "right" if expected in hits else "misplaced" if hits else "missing"
            )
            if fmt == "F2":
                rows = {where[0] for where in hits}
                paragraph_verdicts[marker] = (
                    "right" if i in rows else "misplaced" if rows else "missing"
                )
    return verdicts, paragraph_verdicts


def expected_keys(fmt: str):
    shape = schema(fmt)
    if fmt == "F2":
        return {k: set(v["properties"]) for k, v in shape["properties"].items()}
    return set(shape["properties"])


def shape_report(fmt: str, content: str) -> dict:
    """Valid JSON, how a reply that is not valid JSON ends, exact keys, empty values."""
    report = {"valid_json": False, "ran_on": None, "exact_keys": False, "empty_values": None}
    try:
        reply = json.loads(content)
        report["valid_json"] = True
        if content != content.rstrip():
            report["ran_on"] = "trailing whitespace"
    except json.JSONDecodeError:
        reply = None
        start = content.find("{")
        if start >= 0:
            try:
                reply, end = json.JSONDecoder().raw_decode(content, start)
                report["ran_on"] = "trailing junk" if content[end:].strip() else None
            except json.JSONDecodeError:
                reply = None
    if not isinstance(reply, dict):
        return report | {"reply": None}
    wanted = expected_keys(fmt)
    if fmt == "F2":
        got = {k: set(v) if isinstance(v, dict) else None for k, v in reply.items()}
        values = [v for inner in reply.values() if isinstance(inner, dict)
                  for v in inner.values()]  # fmt: skip
    else:
        got = set(reply)
        values = list(reply.values())
    report["exact_keys"] = got == wanted
    report["empty_values"] = sum(not (isinstance(v, str) and v.strip()) for v in values)
    report["content_chars"] = sum(len(v) for v in values if isinstance(v, str))
    return report | {"reply": reply}


def _post(path: str, body: dict, timeout: float = 600) -> dict:
    request = urllib.request.Request(
        OLLAMA + path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _get(path: str) -> dict:
    with urllib.request.urlopen(OLLAMA + path, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def gpu_share(model: str) -> tuple[float | None, int | None]:
    """size_vram / size and size (bytes) of the loaded model, from /api/ps."""
    for loaded in _get("/api/ps").get("models", []):
        if loaded.get("name") == model or loaded.get("model") == model:
            size = loaded.get("size") or 0
            return (round(loaded.get("size_vram", 0) / size, 4) if size else None), size
    return None, None


TIMINGS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration",
           "prompt_eval_count", "eval_count", "done_reason")  # fmt: skip


def run_call(fmt, seed, messages, system, num_predict) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, *messages],
        "stream": False,
        "think": False,
        "format": schema(fmt),
        "options": {"temperature": 0.15, "seed": seed, "num_ctx": NUM_CTX,
                    "num_predict": num_predict},
        "keep_alive": "15m",
    }  # fmt: skip
    started = time.perf_counter()
    response = _post("/api/chat", body)
    wall = time.perf_counter() - started
    share, size = gpu_share(MODEL)
    content = response.get("message", {}).get("content", "") or ""
    shape = shape_report(fmt, content)
    verdicts, paragraph_verdicts = placements(fmt, shape["reply"])
    eval_count = response.get("eval_count") or 0
    content_share = shape.get("content_chars", 0) / len(content) if content else 0
    return {
        "format": fmt, "seed": seed, "num_predict": num_predict, "num_ctx": NUM_CTX,
        **{k: response.get(k) for k in TIMINGS},
        "wall_seconds": round(wall, 3), "gpu_share": share, "size_bytes": size,
        **{k: v for k, v in shape.items() if k != "reply"},
        # Estimated by character share: Ollama reports no per-value token counts.
        "content_tokens_est": round(eval_count * content_share),
        "overhead_tokens_est": eval_count - round(eval_count * content_share),
        "placement": verdicts, "paragraph_placement": paragraph_verdicts,
        "content": content, "raw_response": response,
    }  # fmt: skip


def counts(verdicts: dict) -> dict:
    values = list(verdicts.values())
    return {k: values.count(k) for k in ("right", "misplaced", "missing")}


def summarise(calls: list[dict]) -> dict:
    out = {}
    for fmt in FORMATS:
        rows = [c for c in calls if c["format"] == fmt]
        right = sum(counts(c["placement"])["right"] for c in rows)
        misplaced = sum(counts(c["placement"])["misplaced"] for c in rows)
        missing = sum(counts(c["placement"])["missing"] for c in rows)
        shape_ok = all(
            c["valid_json"] and c["exact_keys"] and c["empty_values"] == 0
            and c["done_reason"] == "stop"
            for c in rows
        )
        share = right / (right + misplaced) if right + misplaced else None
        entry = {
            "replies": len(rows),
            "valid_json": sum(c["valid_json"] for c in rows),
            "exact_keys": sum(c["exact_keys"] for c in rows),
            "replies_with_empty_values": sum(bool(c["empty_values"]) for c in rows),
            "done_reason_stop": sum(c["done_reason"] == "stop" for c in rows),
            "ran_on": [f"seed {c['seed']} turn {c['turn']}: {c['ran_on']}"
                       for c in rows if c["ran_on"]],  # fmt: skip
            "markers_right": right, "markers_misplaced": misplaced,
            "markers_missing": missing,
            "placement_share_of_surviving": round(share, 4) if share is not None else None,
            "shape_rule_met": shape_ok,
        }  # fmt: skip
        if fmt == "F2":
            pr = sum(counts(c["paragraph_placement"])["right"] for c in rows)
            pm = sum(counts(c["paragraph_placement"])["misplaced"] for c in rows)
            entry["paragraph_level_share"] = round(pr / (pr + pm), 4) if pr + pm else None
        if fmt in ("F1", "F2"):
            entry["goes_to_stage_1"] = bool(
                shape_ok and share is not None and share >= PLACEMENT_SHARE
            )
        out[fmt] = entry
    return out


def stat_prompts() -> tuple[str, str, str, str]:
    """STAT's real rewriting system prompt, its example, the A2 prompt and the level."""
    from thesis_tool.adapter import (
        REWRITE_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        Adapter,
        _steps_down,
    )
    from thesis_tool.profiler import get_profiler

    profiler = get_profiler()
    class NoModel:  # the adapter only builds the prompt here
        def chat(self, **_):
            raise AssertionError("no model call")

    adapter = Adapter(profiler, NoModel())
    text = source_text()
    before = profiler.diagnose(text)
    prompt = adapter._rewrite_prompt(
        text, "A2", [], _steps_down(before.overall_level, "A2") > 0,
        before.proper_nouns, profiler.mwe_profile(text).expressions, [],
    )  # fmt: skip
    real_example = REWRITE_SYSTEM_PROMPT.split("\n", 1)[1]
    assert REWRITE_SYSTEM_PROMPT.startswith(SYSTEM_PROMPT)
    return REWRITE_SYSTEM_PROMPT, real_example, prompt, before.overall_level


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(PROJECT_DIR), *args], capture_output=True,
                          text=True, encoding="utf-8")  # fmt: skip
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rescore", action="store_true",
                        help="score the saved calls.jsonl again into summary_rescored.json")
    args = parser.parse_args(argv)
    if args.rescore:
        return rescore(args.out_dir)
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists; result folders are never overwritten.")
    args.out_dir.mkdir(parents=True)
    from thesis_tool.adapter import _wrap_source, word_count

    real_system, real_example, prompt, source_level = stat_prompts()
    text = source_text()
    words = word_count(text)
    plain_source = _wrap_source(text)
    if not prompt.endswith(plain_source):
        raise SystemExit("The A2 prompt no longer ends with the source.")
    calls = []
    log = (args.out_dir / "calls.jsonl").open("w", encoding="utf-8", newline="\n")
    for fmt in FORMATS:
        system = system_prompt(fmt, real_system, real_example)
        user = prompt[: -len(plain_source)] + _wrap_source(labelled_source(fmt))
        num_predict = max(256, int(words * 2.5)) + (
            KEY_ALLOWANCE * key_count(fmt) if fmt != "F0" else 0
        )
        for seed in SEEDS:
            messages = [{"role": "user", "content": user}]
            first = run_call(fmt, seed, messages, system, num_predict) | {"turn": 1}
            messages += [
                {"role": "assistant", "content": first["content"]},
                {"role": "user", "content": CORRECTION.format(*CORRECTED)},
            ]
            second = run_call(fmt, seed, messages, system, num_predict) | {"turn": 2}
            for call in (first, second):
                calls.append(call)
                log.write(json.dumps(call, ensure_ascii=False) + "\n")
                log.flush()
                print(
                    f"{fmt} seed {seed} turn {call['turn']}: json={call['valid_json']} "
                    f"keys={call['exact_keys']} empty={call['empty_values']} "
                    f"done={call['done_reason']} eval={call['eval_count']} "
                    f"gpu={call['gpu_share']} {counts(call['placement'])}",
                    flush=True,
                )
    log.close()
    model = next(m for m in _get("/api/tags")["models"] if m["name"] == MODEL)
    summary = {
        "passage_words": words,
        "passage_source_level": source_level,
        "markers": [m for paragraph in PASSAGE for _, m in paragraph],
        "corrected_sentences": CORRECTED,
        "rules": {
            "F1": "all 10 replies valid JSON, exact keys, no empty value, done_reason "
                  "stop, and >=95% of surviving markers under the right paragraph key",
            "F2": "the same shape rule and >=95% of surviving markers under the right "
                  "sentence key",
        },  # fmt: skip
        "formats": summarise(calls),
        "prompts": {fmt: {"system": system_prompt(fmt, real_system, real_example),
                          "source_block": _wrap_source(labelled_source(fmt))}
                    for fmt in FORMATS},  # fmt: skip
        "shared_prompt_without_source": prompt[: -len(plain_source)],
        "correction_turn": CORRECTION.format(*CORRECTED),
    }
    info = {
        "server": "local",
        "operating_system": "Windows 11",
        "hardware": "RTX 3070, 16 GB RAM",
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "ollama_version": _get("/api/version")["version"],
        "model": MODEL,
        "model_digest": model["digest"],
        "model_quantization": model.get("details", {}).get("quantization_level"),
        "model_options": {"temperature": 0.15, "seeds": list(SEEDS), "num_ctx": NUM_CTX,
                          "num_predict": f"max(256, 2.5 x {words} words) + "
                                         f"{KEY_ALLOWANCE} per key for F1/F2",
                          "think": False, "keep_alive": "15m"},  # fmt: skip
        "gpu_cpu_split": ollama_ps_split(),
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Rehaul Stage 0 Part A format check; makes no study text.",
    }
    for name, data in (("summary.json", summary), ("RUN_INFO.json", info)):
        with (args.out_dir / name).open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(summary["formats"], indent=2))
    return 0


def rescore(folder: Path) -> int:
    """Placement scored again from the saved replies; the model is not called."""
    calls = [json.loads(line) for line in
             (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for call in calls:
        shape = shape_report(call["format"], call["content"])
        call["placement"], call["paragraph_placement"] = placements(
            call["format"], shape["reply"]
        )
    result = {
        "note": "Scored again from calls.jsonl: spelled-out numbers count as their "
                "marker, and F0 is split into paragraphs after STAT's own "
                "break restoration (_restore_breaks).",
        "formats": summarise(calls),
        "per_call": [{"format": c["format"], "seed": c["seed"], "turn": c["turn"],
                      **counts(c["placement"])} for c in calls],
    }  # fmt: skip
    with (folder / "summary_rescored.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(result["formats"], indent=2))
    return 0


def ollama_ps_split() -> str | None:
    """The PROCESSOR column of `ollama ps` for the model, e.g. "100% GPU"."""
    done = subprocess.run(["ollama", "ps"], capture_output=True, text=True, encoding="utf-8")
    for line in done.stdout.splitlines():
        if line.startswith(MODEL):
            return next((p.strip() for p in line.split("  ") if "GPU" in p or "CPU" in p), None)
    return None


if __name__ == "__main__":
    sys.exit(main())
