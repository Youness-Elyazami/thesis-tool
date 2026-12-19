"""Rehaul Stage 1, Part C: compare versions of STAT with E0, passage by passage.

Read-only: nothing is generated and no result folder is changed. Each version is a
pair of run_stress.py folders, one per experimental condition ("without i+1" first).
For every delivered text it reports hard words left; the composite, lexical (with and
without the target words) and syntactic scores; clauses and words per sentence; the
level on target; the word-count limit; missing keywords; meaning warnings; leaked
instructions; repeated clauses; names and numbers of the source that the text lost;
new vague words (place, thing, stuff, way, something, someone); and every attempt
with the same counts. A NEAR-SOURCE DELIVERY is a delivered text with 30 or more
hard words or a failed copy check; for each, the ranking entry that made it beat
every simpler attempt is named. It also counts COPIED-AND-CONTINUED replies (50 or
more source words repeated exactly at the start, then new text) and replies with
more paragraphs than the source before any repair (only where run_stress.py kept
the raw replies; the original E0 runs did not).

    uv run python scripts/compare_versions.py --version E0 benchmarks/results/rehaul_e0_no_i1 \\
        benchmarks/results/rehaul_e0_i1 --version E1 benchmarks/results/rehaul_e1_no_i1 \\
        benchmarks/results/rehaul_e1_i1 --json benchmarks/results/rehaul_stage1_comparison.json

The first --version is the reference that the others are compared with.
"""

import argparse
import json
import re
import statistics
import sys
from functools import cache
from pathlib import Path

from thesis_tool.adapter import Adapter, _split_paragraphs, instruction_leak
from thesis_tool.meaning_checks import numbers_in
from thesis_tool.profiler import get_profiler

CONDITIONS = ("no_i1", "i1")
NEAR_SOURCE_HARD = 30
COPIED_START_WORDS = 50
COPY_CHECKS = ("copy", "near_copy", "kept_hard")
VAGUE = ("place", "thing", "stuff", "way", "something", "someone")
MEANING = {"negation": "Lost negation", "numbers": "Numbers changed", "caution": "Lost caution"}
WORD = re.compile(r"\w+(?:'\w+)*")
EQUAL_COMPOSITE = 0.05  # composite differences up to this count as equal
# Measures where a passage improved, stayed equal or got worse (lower is better).
COMPARED = ("hard_words", "composite", "missing_keywords", "names_numbers_lost", "vague_new")


class _NoModel:
    def chat(self, **_):
        raise AssertionError("this script makes no model call")


@cache
def tools():
    profiler = get_profiler()
    return profiler, Adapter(profiler, _NoModel())


def load(folder: Path) -> dict[str, dict]:
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return {row["id"]: row for row in rows}


def failures(folder: Path) -> list[str]:
    audit = folder / "stress_full_audit.json"
    if not audit.exists():
        return []
    return sorted(json.loads(audit.read_text(encoding="utf-8")).get("failures", {}))


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold().replace("\u2019", "'"))


def vague_counts(text: str) -> dict[str, int]:
    profiler, _ = tools()
    lemmas = [t.lemma_.lower() for t in profiler.tokens(text)]
    return {v: lemmas.count(v) for v in VAGUE}


def vague_new(source: str, text: str) -> int:
    """New uses of the vague words, by lemma: uses beyond the source's own."""
    before, after = vague_counts(source), vague_counts(text)
    return sum(max(0, after[v] - before[v]) for v in VAGUE)


def names_numbers_lost(source: str, text: str) -> list[str]:
    """Names (as the profiler finds them) and numbers of the source missing from text."""
    profiler, _ = tools()
    plain = " ".join(text.split()).casefold()
    names = [n for n in profiler.diagnose(source).proper_nouns
             if " ".join(n.split()).casefold() not in plain]  # fmt: skip
    return names + sorted(numbers_in(source) - numbers_in(text))


def repeated_clauses(source: str, text: str) -> int:
    """Clause pairs that repeat each other beyond those the source already has."""
    _, adapter = tools()
    return max(0, adapter._echoes(text) - adapter._echoes(source))


def reply_text(content: str | None) -> str | None:
    """The text inside a raw reply: adapted_text, or the paragraph keys joined by
    blank lines (E2); for unfinished JSON, what follows the first key."""
    if not content:
        return None
    start = content.find("{")
    try:
        value, _ = json.JSONDecoder(strict=False).raw_decode(content, max(start, 0))
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        if isinstance(value.get("adapted_text"), str):
            return value["adapted_text"]
        keyed = [v for k, v in sorted(value.items(), key=lambda kv: kv[0])
                 if re.fullmatch(r"p\d+", k) and isinstance(v, str)]  # fmt: skip
        return "\n\n".join(keyed) if keyed else None
    first = re.search(r'"(?:adapted_text|p\d+)"\s*:\s*"', content)
    if not first:
        return content
    rest = re.sub(r'"\s*,\s*"p\d+"\s*:\s*"', "\n\n", content[first.end():])
    return rest.replace("\\n", "\n").replace('\\"', '"')


def reply_paragraphs(content: str | None) -> int | None:
    text = reply_text(content)
    return len(_split_paragraphs(text.strip())[0]) if text else None


def copied_start(source: str, text: str | None) -> int:
    """Source words repeated exactly at the start of a reply, if new text follows."""
    if not text:
        return 0
    one, other = words(source), words(text)
    same = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))
    return same if len(other) > same else 0


def winner(entries: list[dict]) -> dict | None:
    return next((e for e in entries if e.get("won")), None)


def decided_by(won: dict, other: dict) -> str | None:
    """The first ranking entry, in ranking order, where the winner beat `other`."""
    for key, value in won["ranking"].items():
        theirs = other["ranking"].get(key)
        if theirs != value:
            return key if value > theirs else None
    return None


def attempts(row: dict) -> list[dict]:
    record = row["summary_row"].get("attempt_records")
    return json.loads(record)["attempts"] if record else []


def attempt_facts(row: dict) -> list[dict]:
    source = row["source_text"]
    facts = []
    for entry in attempts(row):
        calls = entry.get("calls", [])
        fact = {
            "attempt": entry["attempt"],
            "kind": "repair" if "sentence_repairs" in entry
            else "draft" if entry.get("draft_shown") else "rewrite",
            "invalid": bool(entry.get("invalid_reply")),
            "timed_out": bool(entry.get("timed_out")),
            "text_limit": bool(entry.get("text_limit")),
            "cut_off": any(c.get("done_reason") == "length" for c in calls),
            "seconds": round(sum((c.get("total_duration") or 0) for c in calls) / 1e9, 2),
        }
        if "text" in entry:
            text = entry["text"]
            failed = set(entry["failed_checks"])
            fact |= {
                "won": entry.get("won", False),
                "hard_words": entry["above_target"],
                "missing_keywords": len(entry["missing"]),
                **{f"lost_{k}": -entry["ranking"][f"fewer_lost_{k}"] for k in MEANING},
                "failed_checks": sorted(failed),
                "copy_failed": bool(failed & set(COPY_CHECKS)),
                "leak": "leak" in failed,
                "repeated_clauses": repeated_clauses(source, text),
                "names_numbers_lost": len(names_numbers_lost(source, text)),
                "vague_new": vague_new(source, text),
            }
        facts.append(fact)
    return facts


def near_source(row: dict) -> dict | None:
    """A delivered text with 30+ hard words or a failed copy check, and why it won."""
    entries = [e for e in attempts(row) if "text" in e]
    won = winner(entries)
    if won is None:
        return None
    hard = len(row["remaining_above_target_words"])
    copied = sorted(set(won["failed_checks"]) & set(COPY_CHECKS))
    if hard < NEAR_SOURCE_HARD and not copied:
        return None
    simpler = [e for e in entries if e is not won and e["above_target"] < won["above_target"]]
    return {
        "hard_words": hard, "failed_copy_checks": copied,
        "composite": row["summary_row"]["adapted_composite_score"],
        "won_attempt": won["attempt"],
        "beat_simpler_attempts_by": sorted({
            f"attempt {e['attempt']}: {decided_by(won, e)}" for e in simpler
        }),
    }  # fmt: skip


def text_facts(row: dict) -> dict:
    summary, source, text = row["summary_row"], row["source_text"], row["adapted_text"]
    lost = names_numbers_lost(source, text)
    prompts = row.get("prompts", [])
    raw = [p.get("reply") for p in prompts if p.get("kind") == "rewrite"]
    has_raw = any("reply" in p for p in prompts)
    source_paragraphs = len(_split_paragraphs(source)[0])
    texts = [reply_text(r) for r in raw] if has_raw else [
        e.get("text") or e.get("reply") for e in attempts(row) if "sentence_repairs" not in e
    ]  # fmt: skip
    facts = attempt_facts(row)
    record = json.loads(summary["attempt_records"]) if summary.get("attempt_records") else {}
    won = next((f for f in facts if f.get("won")), {})
    return {
        "target": summary["target_level"],
        "level": summary["adapted_level"],
        "on_target": summary["adapted_level"] == summary["target_level"],
        "hard_words": len(row["remaining_above_target_words"]),
        "composite": summary["adapted_composite_score"],
        "lexical": summary["adapted_lexical_score"],
        "lexical_without_targets": summary["adapted_lexical_score_excl_targets"],
        "syntactic": summary["adapted_syntactic_score"],
        "clauses_per_sentence": summary["adapted_subordinate_clauses"],
        "words_per_sentence": summary["adapted_words_per_sentence"],
        "within_word_limit": bool(summary["within_parity"]),
        "missing_keywords": len(json.loads(summary["missing_keywords"])),
        **{f"warning_{k}": any(w.startswith(v) for w in row["warnings"])
           for k, v in MEANING.items()},  # fmt: skip
        "leaked_instructions": bool(instruction_leak(text, source)) or bool(won.get("leak")),
        "repeated_clauses": repeated_clauses(source, text),
        "names_numbers_lost": len(lost),
        "names_numbers_lost_list": lost,
        "vague_new": vague_new(source, text),
        "invalid_replies": sum(f["invalid"] for f in facts),
        "cut_off_replies": sum(f["cut_off"] for f in facts),
        "timed_out_calls": sum(f["timed_out"] for f in facts),
        "unfinished": bool(record.get("unfinished")),
        "attempts_used": summary["attempts"],
        "won_attempt": won.get("attempt"),
        "seconds": summary["generation_latency_ms"] / 1000,
        "copied_and_continued": sum(copied_start(source, t) >= COPIED_START_WORDS for t in texts),
        "more_paragraphs_than_source": sum(
            (reply_paragraphs(r) or 0) > source_paragraphs for r in raw
        ) if has_raw else None,
        "near_source": near_source(row),
        "attempt_facts": facts,
    }


def gaps(no_i1: dict[str, dict], i1: dict[str, dict], skip: set[str] = frozenset()) -> dict:
    """Mean i+1 minus without-i+1 differences over the shared passages not skipped."""
    ids = sorted((no_i1.keys() & i1.keys()) - skip)
    out = {"pairs": len(ids)}
    for measure in ("composite", "lexical", "syntactic"):
        values = [i1[i][measure] - no_i1[i][measure] for i in ids]
        out[measure] = round(statistics.mean(values), 3) if values else None
    return out


def total(facts: list[dict]) -> dict:
    """Sums and means over delivered texts."""
    def mean(key):
        values = [f[key] for f in facts if f[key] is not None]
        return round(statistics.mean(values), 3) if values else None

    def count(key):
        return sum(bool(f[key]) for f in facts)

    def summed(key):
        values = [f[key] for f in facts if f[key] is not None]
        return sum(values) if values else None

    return {
        "texts": len(facts),
        "on_target": count("on_target"),
        "hard_words": summed("hard_words"),
        **{key: mean(key) for key in ("composite", "lexical", "lexical_without_targets",
                                      "syntactic", "clauses_per_sentence",
                                      "words_per_sentence", "seconds")},  # fmt: skip
        "outside_word_limit": sum(not f["within_word_limit"] for f in facts),
        "missing_keywords": summed("missing_keywords"),
        **{f"texts_warning_{k}": count(f"warning_{k}") for k in MEANING},
        "meaning_warnings": sum(count(f"warning_{k}") for k in MEANING),
        "texts_leaked_instructions": count("leaked_instructions"),
        "texts_repeated_clauses": count("repeated_clauses"),
        "names_numbers_lost": summed("names_numbers_lost"),
        "vague_new": summed("vague_new"),
        "texts_invalid_reply": count("invalid_replies"),
        "cut_off_replies": summed("cut_off_replies"),
        "unfinished": count("unfinished"),
        "copied_and_continued": summed("copied_and_continued"),
        "more_paragraphs_than_source": summed("more_paragraphs_than_source"),
        "near_source": count("near_source"),
        "attempt_summary": attempt_summary(facts),
        "attempts_used": dict(sorted({
            n: sum(f["attempts_used"] == n for f in facts) for n in {f["attempts_used"] for f in facts}
        }.items())),  # fmt: skip
    }


def attempt_summary(facts: list[dict]) -> dict:
    """Per attempt number, and what happened after a first attempt that was a copy."""
    by_number = {}
    for number in (1, 2, 3):
        made = [a for f in facts for a in f["attempt_facts"] if a["attempt"] == number]
        valid = [a for a in made if "hard_words" in a]

        def mean(key, rows=valid):
            return round(statistics.mean(a[key] for a in rows), 2) if rows else None

        by_number[number] = {
            "made": len(made), "valid": len(valid),
            "invalid": sum(a["invalid"] for a in made),
            "kinds": {k: sum(a["kind"] == k for a in made) for k in ("rewrite", "draft", "repair")},
            "won": sum(a.get("won", False) for a in valid),
            "hard_words_mean": mean("hard_words"),
            "missing_keywords": sum(a["missing_keywords"] for a in valid),
            "copy_failed": sum(a["copy_failed"] for a in valid),
            "leak": sum(a["leak"] for a in valid),
            "repeated_clauses": sum(bool(a["repeated_clauses"]) for a in valid),
            "names_numbers_lost": sum(a["names_numbers_lost"] for a in valid),
            "vague_new_mean": mean("vague_new"),
        }  # fmt: skip

    def second_after(copied: bool) -> list[tuple[dict, dict]]:
        pairs = []
        for f in facts:
            first = next((a for a in f["attempt_facts"] if a["attempt"] == 1), None)
            second = next((a for a in f["attempt_facts"] if a["attempt"] == 2), None)
            if first and second and "hard_words" in first and "hard_words" in second \
                    and first["copy_failed"] is copied:
                pairs.append((first, second))
        return pairs

    after = {}
    for label, copied in (("after_copy", True), ("after_no_copy", False)):
        pairs = second_after(copied)
        after[label] = {
            "texts": len(pairs),
            "second_vague_new_mean": round(statistics.mean(b["vague_new"] for _, b in pairs), 2)
            if pairs else None,
            "second_lost_more_keywords": sum(
                b["missing_keywords"] > a["missing_keywords"] for a, b in pairs
            ),
        }  # fmt: skip
    return {"by_attempt": by_number, **after,
            "finished_first": sum(f["attempts_used"] == 1 for f in facts),
            "needed_third": sum(f["attempts_used"] == 3 for f in facts)}  # fmt: skip


def change(base: float | int, other: float | int, key: str) -> str:
    if base is None or other is None:
        return "n/a"
    difference = other - base
    if abs(difference) <= (EQUAL_COMPOSITE if key == "composite" else 0):
        return "equal"
    return "improved" if difference < 0 else "worse"


def version_report(folders: tuple[Path, Path]) -> dict:
    rows = {c: load(f) for c, f in zip(CONDITIONS, folders)}
    facts = {c: {i: text_facts(r) for i, r in rows[c].items()} for c in CONDITIONS}
    near = {i for c in CONDITIONS for i, f in facts[c].items() if f["near_source"]}
    hard = {i for c in CONDITIONS for i, f in facts[c].items()
            if f["hard_words"] >= NEAR_SOURCE_HARD}  # fmt: skip
    return {
        "folders": [str(f) for f in folders],
        "failed_passages": {c: failures(f) for c, f in zip(CONDITIONS, folders)},
        "facts": facts,
        "totals": {
            **{c: total(list(facts[c].values())) for c in CONDITIONS},
            "both": total([*facts["no_i1"].values(), *facts["i1"].values()]),
        },
        "gap": {
            "all_pairs": gaps(facts["no_i1"], facts["i1"]),
            "without_near_source_pairs": gaps(facts["no_i1"], facts["i1"], near),
            "without_pairs_with_30_hard_words": gaps(facts["no_i1"], facts["i1"], hard),
        },
    }


def against(base: dict, other: dict) -> dict:
    """Per passage and condition: which measures improved, stayed equal or got worse."""
    out = {}
    for condition in CONDITIONS:
        one, two = base["facts"][condition], other["facts"][condition]
        for key in COMPARED:
            verdicts = [change(one[i][key], two[i][key], key) for i in sorted(one.keys() & two.keys())]
            entry = out.setdefault(key, {})
            entry[condition] = {v: verdicts.count(v) for v in ("improved", "equal", "worse")}
    for key in COMPARED:
        out[key]["both"] = {
            v: out[key]["no_i1"][v] + out[key]["i1"][v] for v in ("improved", "equal", "worse")
        }
    return out


def print_report(name: str, report: dict, compared: dict | None) -> None:
    print(f"\n=== {name}: {' + '.join(report['folders'])}")
    for condition in (*CONDITIONS, "both"):
        t = report["totals"][condition]
        print(f"  [{condition}] texts {t['texts']}, on target {t['on_target']}, composite "
              f"{t['composite']} (lexical {t['lexical']}, without targets "
              f"{t['lexical_without_targets']}, syntactic {t['syntactic']}), clauses/sentence "
              f"{t['clauses_per_sentence']}, words/sentence {t['words_per_sentence']}")
        print(f"      hard words {t['hard_words']}, outside word limit {t['outside_word_limit']}, "
              f"missing keywords {t['missing_keywords']}, meaning warnings "
              f"{t['meaning_warnings']} (neg {t['texts_warning_negation']} / num "
              f"{t['texts_warning_numbers']} / caution {t['texts_warning_caution']}), leaked "
              f"{t['texts_leaked_instructions']}, repeated clauses {t['texts_repeated_clauses']}, "
              f"names/numbers lost {t['names_numbers_lost']}, new vague words {t['vague_new']}")
        print(f"      invalid-reply texts {t['texts_invalid_reply']}, cut-off replies "
              f"{t['cut_off_replies']}, unfinished {t['unfinished']}, copied-and-continued "
              f"{t['copied_and_continued']}, more paragraphs than source "
              f"{t['more_paragraphs_than_source']}, near-source {t['near_source']}, attempts "
              f"{t['attempts_used']}, seconds/text {t['seconds']}")  # fmt: skip
    summary = report["totals"]["both"]["attempt_summary"]
    for number, row in summary["by_attempt"].items():
        print(f"  attempt {number} (both): {row}")
    print(f"  after a copied first attempt: {summary['after_copy']}; after none: "
          f"{summary['after_no_copy']}; finished on the first attempt "
          f"{summary['finished_first']}, needed a third {summary['needed_third']}")
    for label, gap in report["gap"].items():
        print(f"  gap i+1 minus without, {label}: {gap}")
    for condition in CONDITIONS:
        for pid, f in sorted(report["facts"][condition].items()):
            if f["near_source"]:
                print(f"  near-source {pid} {condition}: {f['near_source']}")
    if compared:
        for key, verdicts in compared.items():
            print(f"  vs reference, {key}: {verdicts['both']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", nargs=3, action="append", required=True,
                        metavar=("NAME", "NO_I1", "I1"))  # fmt: skip
    parser.add_argument("--json", type=Path, help="also write everything to this new file")
    args = parser.parse_args(argv)
    reports = {name: version_report((Path(a), Path(b))) for name, a, b in args.version}
    base = next(iter(reports))
    comparisons = {name: against(reports[base], r) for name, r in reports.items() if name != base}
    for name, report in reports.items():
        print_report(name, report, comparisons.get(name))
    if args.json:
        with args.json.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump({"reference": base, "versions": reports, "against_reference": comparisons},
                      handle, ensure_ascii=False, indent=1)  # fmt: skip
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
