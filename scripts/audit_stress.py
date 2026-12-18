"""Forensic audit of a stress run: anomaly flags, statistics and report tables.

Reads results.jsonl (or stress_full_audit.json) from a stress run directory and
writes, next to it:
  stress_v13_100_metrics.csv   one flat row per passage, for statistical software
  audit_findings.json          every flag with its evidence, per passage
  report_tables.md             descriptive statistics and breakdown tables

    .venv/Scripts/python scripts/audit_stress.py benchmarks/results/stress_v13_100
"""

import csv
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from thesis_tool.adapter import (
    CLAUSE_VERB,
    MALFORMED_MARKS,
    MAX_GLOSS_WORDS,
    MAX_SENTENCE_LENGTH,
    PARITY_PCT,
    PROMPT_LEAK,
    WORD,
    Adapter,
    _gloss_ceiling,
    _gloss_of,
    _jaccard,
    _overlap,
    _split_paragraphs,
    instruction_leak,
    split_blocks,
    word_count,
)
from thesis_tool.profiler import GRANULAR_LEVELS, get_profiler
from run_benchmark import NoModel

ECHO = 0.90
NEAR = 0.55
TARGET = "A2+"
HIGH_BANDS = ("B2", "C1", "C2")
# Independent of STAT's own leak check: wording a model copies from its prompt.
META_SCAN = re.compile(
    r"adapted[_ ]text|<\/?(?:sentence|source)>|\bJSON\b|\bCEFR\b|\b[ABC][12]\+?\b"
    r"|\bkeywords?\b|\bgloss(?:es|ed)?\b|between (?:two )?commas|simplified (?:sentence|text|version)"
    r"|\bhere is\b|\bthe (?:original|source) (?:text|sentence)\b|\brewrite\b|\bas requested\b"
    r"|\bprotected\b|\bexplanation of\b|\b3 to 6\b|\{|\}",
    re.IGNORECASE,
)


def level_step(level: str | None) -> int | None:
    return GRANULAR_LEVELS.index(level) if level in GRANULAR_LEVELS else None


def describe(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {}
    q = st.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return {
        "n": len(values), "mean": st.mean(values),
        "sd": st.stdev(values) if len(values) > 1 else 0.0,
        "median": st.median(values), "q1": q[0], "q3": q[2], "iqr": q[2] - q[0],
        "min": min(values), "max": max(values),
    }  # fmt: skip


def high_vocab(profile: dict) -> tuple[int, float]:
    """B2-C2 distinct content lemmas: count and share of all distinct content lemmas."""
    examples = profile["lexical"]["cefr_examples"]
    total = sum(len(v) for v in examples.values())
    high = sum(len(examples.get(band, [])) for band in HIGH_BANDS)
    return high, (100 * high / total if total else 0.0)


def sentences(profiler, text: str) -> list[str]:
    return [s.text.strip() for s in profiler.parse(text).sents if s.text.strip()]


def load(run_dir: Path) -> tuple[list[dict], dict]:
    audit_path = run_dir / "stress_full_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    jsonl = run_dir / "results.jsonl"
    if jsonl.exists():
        rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    else:
        rows = audit.get("results", [])
    latest = {r["id"]: r for r in rows}  # a resumed run keeps the last record per id
    return sorted(latest.values(), key=lambda r: r["id"]), audit.get("failures", {})


def keyword_outcomes(profiler, r: dict) -> list[dict]:
    """One row per protected keyword: outcome category and its evidence."""
    kv = r["keyword_verification"]
    meta = {m["keyword"]: m for m in r.get("keyword_meta", [])}
    text = r["adapted_text"]
    tokens = profiler.tokens(text)
    plain, repaired = set(), set()
    for entry in kv["attempt_log"]:
        for rep in entry.get("sentence_repairs", []):
            if rep["accepted"]:
                repaired.update(rep["keywords"])
                if rep.get("plain"):
                    plain.update(rep["keywords"])
    rows = []
    for k in kv["keywords"]:
        if not k["in_source"]:
            continue
        found = profiler.occurrences(k["keyword"], tokens)
        form = text[found[0][0].idx : found[0][-1].idx + len(found[0][-1])] if found else k["keyword"]
        gloss = _gloss_of(form, text) if found else None
        if k["keyword"] in kv["missing"] or not found:
            outcome = "missing"
        elif k["glossed"] and gloss:
            outcome = "comma_gloss"
        elif k["glossed"]:
            outcome = "gloss_flag_without_gloss"
        elif k["keyword"] in plain:
            outcome = "plain_restore"
        else:
            outcome = "untouched"
        m = meta.get(k["keyword"], {})
        rows.append({
            "id": r["id"], "keyword": k["keyword"], "lemma": k["lemma"],
            "cefr": k["cefr_level"] or m.get("cefr_level") or "unknown",
            "multi_word": m.get("multi_word", len(k["keyword"].split()) > 1),
            "outcome": outcome, "glossed_flag": k["glossed"], "gloss": gloss,
            "survived_flag": k["survived"], "found_in_text": bool(found),
            "repaired": k["keyword"] in repaired, "plain": k["keyword"] in plain,
        })  # fmt: skip
    return rows


def audit_passage(profiler, adapter, r: dict, kw_rows: list[dict]) -> dict:
    src, out = r["source_text"], r["adapted_text"]
    flags: dict[str, list] = defaultdict(list)
    warnings = r["warnings"]
    a = r["adaptation"]

    # 1. leakage
    if r["summary_row"].get("leaked_instructions"):
        flags["leak_stat"].append(instruction_leak(out, src))
    for match in META_SCAN.finditer(out):
        if not re.search(re.escape(match.group()), src, re.IGNORECASE):
            flags["leak_scan"].append(match.group())
    if PROMPT_LEAK.search(out):
        flags["leak_prompt_regex"].append(PROMPT_LEAK.search(out).group())

    # 2. echoes and near copies. STAT's _overlap is the maximum over paragraphs, so
    # the whole-text Jaccard and each source paragraph's best match are kept apart.
    target = a["target_level"]
    whole = _jaccard(src, out)
    stat_overlap = _overlap(src, out)
    blocks, _ = split_blocks(src)
    src_paras, out_paras = _split_paragraphs(src)[0], _split_paragraphs(out)[0]
    para_overlaps = [max(_jaccard(sp, op) for op in out_paras) for sp in src_paras]
    if whole >= ECHO or out.strip() == src.strip():
        flags["echo_passage"].append(round(whole, 3))
    elif whole > NEAR:
        flags["near_copy_passage"].append(round(whole, 3))
    verbatim = [i for i, ov in enumerate(para_overlaps, 1) if ov >= ECHO]
    if verbatim:
        flags["verbatim_paragraph"].append(verbatim)
    near = [i for i, ov in enumerate(para_overlaps, 1) if NEAR < ov < ECHO]
    if near:
        flags["near_copy_paragraph"].append(near)
    cursor, block_overlaps = 0, []
    for i, block in enumerate(blocks, 1):
        n = len(_split_paragraphs(block)[0])
        block_overlaps.append(min(para_overlaps[cursor : cursor + n]))
        if block_overlaps[-1] >= ECHO:
            flags["block_echo"].append(i)  # every paragraph of the block verbatim
        cursor += n

    # 3/4. glosses
    ceiling = _gloss_ceiling(target)
    protected = [k["keyword"] for k in kw_rows]
    for k in kw_rows:
        g = k["gloss"]
        if k["outcome"] != "comma_gloss" or not g:
            continue
        if CLAUSE_VERB.search(g):
            flags["gloss_clause"].append((k["keyword"], g))
        if len(WORD.findall(g)) > MAX_GLOSS_WORDS:
            flags["gloss_long"].append((k["keyword"], g))
        if hard := profiler.words_above(g, ceiling, protected):
            flags["gloss_hard_words"].append((k["keyword"], g, hard))
        tail = out[out.lower().find(g.lower()) + len(g):][:40] if g.lower() in out.lower() else ""
        if re.match(r"\s*,[^,.!?]{1,40},", tail):
            flags["gloss_stacked"].append((k["keyword"], g))
    for m in MALFORMED_MARKS.finditer(out):
        if m.group() not in src:
            flags["malformed_marks"].append(out[max(0, m.start() - 25) : m.end() + 5])
    for i, para in enumerate(out_paras, 1):
        if para.strip() and not re.search(r"[.!?][\"'”’)]*$", para.strip()):
            flags["no_final_punct"].append((i, para.strip()[-40:]))

    # 5. structure
    if len(out_paras) != len(src_paras):
        flags["paragraphs_changed"].append((len(src_paras), len(out_paras)))
    out_sents = sentences(profiler, out)
    dupes = [s for s, n in Counter(s.lower() for s in out_sents).items() if n > 1 and len(s.split()) > 3]
    if dupes:
        flags["duplicate_sentence"].extend(dupes)
    echoes = adapter._echoes(out)
    if echoes > adapter._echoes(src):
        flags["repeated_clause"].append(echoes)
    if len(src_paras) == len(out_paras):
        for i, (sp, op) in enumerate(zip(src_paras, out_paras), 1):
            ns, no = len(sentences(profiler, sp)), len(sentences(profiler, op))
            if no < ns:
                flags["paragraph_lost_sentences"].append((i, ns, no))
            sw, ow = word_count(sp), word_count(op)
            if ow < 0.6 * sw:
                flags["paragraph_shrunk"].append((i, sw, ow))
        # misrouting: a keyword now sits in a paragraph whose source never had it
        for k in kw_rows:
            for i, (sp, op) in enumerate(zip(src_paras, out_paras), 1):
                had = bool(profiler.occurrences(k["keyword"], profiler.tokens(sp)))
                has = bool(profiler.occurrences(k["keyword"], profiler.tokens(op)))
                if has and not had:
                    flags["keyword_moved_paragraph"].append((k["keyword"], i))
                if had and not has and k["outcome"] != "missing":
                    flags["keyword_lost_in_paragraph"].append((k["keyword"], i))
    if len(blocks) > 1:
        for entry in r["keyword_verification"]["attempt_log"]:
            for rep in entry.get("sentence_repairs", []):
                block_src = blocks[entry.get("block", 1) - 1]
                for kw in rep["keywords"]:
                    if not profiler.occurrences(kw, profiler.tokens(block_src)):
                        flags["repair_wrong_block"].append((entry.get("block"), kw))

    # 6. alert consistency
    by_kw = {k["keyword"]: k for k in kw_rows}
    for w in warnings:
        if w.startswith("Dropped above-target keywords:"):
            named = w.split(":", 1)[1].split(". Each")[0]
            for kw in [x.strip() for x in named.split(",")]:
                k = by_kw.get(kw)
                if k is None or k["outcome"] != "comma_gloss":
                    flags["alert_dropped_but_not_glossed"].append(
                        (kw, k["outcome"] if k else "unknown")
                    )
        if w.startswith("Protected keywords missing"):
            for kw in w.split(":", 1)[1].rstrip(".").split(","):
                k = by_kw.get(kw.strip())
                if k and k["found_in_text"]:
                    flags["alert_missing_but_present"].append(kw.strip())
    for k in kw_rows:
        if k["outcome"] == "missing" and not any(w.startswith("Protected keywords missing") for w in warnings):
            flags["missing_without_alert"].append(k["keyword"])
        if k["survived_flag"] is True and not k["found_in_text"]:
            flags["survived_flag_but_absent"].append(k["keyword"])
        if k["outcome"] == "gloss_flag_without_gloss":
            flags["glossed_flag_without_gloss"].append(k["keyword"])
    copy_warn = any("nearly verbatim" in w for w in warnings)
    if copy_warn and stat_overlap <= NEAR:  # STAT's own measure, its lowest ceiling
        flags["copy_alert_low_overlap"].append(round(whole, 3))

    # 7. drift and operations
    step = level_step(a["adapted_level"])
    if step is not None and step > level_step(target):
        flags["cefr_above_target"].append(a["adapted_level"])
    if step is not None and step < level_step("A2"):
        flags["cefr_undershoot"].append(a["adapted_level"])
    if abs(a["word_diff_pct"]) > PARITY_PCT:
        flags["word_count_drift"].append(round(a["word_diff_pct"], 1))
    wps = r["after_profile"]["syntactic"]["mean_sentence_length"]
    if wps > MAX_SENTENCE_LENGTH.get(target, 99):
        flags["long_sentences"].append(round(wps, 1))
    return {
        "overlap": whole, "stat_overlap": stat_overlap, "para_overlaps": para_overlaps,
        "block_overlaps": block_overlaps, "verbatim_paragraphs": len(verbatim),
        "flags": dict(flags),
    }  # fmt: skip


def main() -> int:
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/stress_v13_100")
    results, failures = load(run_dir)
    profiler = get_profiler()
    adapter = Adapter(profiler, NoModel())
    findings, metrics, kw_all = {}, [], []
    for r in results:
        kw_rows = keyword_outcomes(profiler, r)
        kw_all += kw_rows
        found = audit_passage(profiler, adapter, r, kw_rows)
        findings[r["id"]] = {**found, "keywords": kw_rows, "warnings": r["warnings"]}
        b, af, a = r["before_profile"], r["after_profile"], r["adaptation"]
        hb, hbp = high_vocab(b)
        ha, hap = high_vocab(af)
        log = r["keyword_verification"]["attempt_log"]
        reps = [rep for e in log for rep in e.get("sentence_repairs", [])]
        counts = Counter(k["outcome"] for k in kw_rows)
        metrics.append({
            "id": r["id"], "discipline": r["discipline"],
            "source_level": b["overall_level"], "adapted_level": af["overall_level"],
            "source_composite": b["composite_score"], "adapted_composite": af["composite_score"],
            "source_dist_a2plus": level_step(b["overall_level"]) - level_step(TARGET),
            "adapted_dist_a2plus": level_step(af["overall_level"]) - level_step(TARGET),
            "source_high_vocab_n": hb, "adapted_high_vocab_n": ha,
            "source_high_vocab_pct": round(hbp, 2), "adapted_high_vocab_pct": round(hap, 2),
            "source_zipf": b["lexical"]["mean_zipf"], "adapted_zipf": af["lexical"]["mean_zipf"],
            "source_wps": b["syntactic"]["mean_sentence_length"],
            "adapted_wps": af["syntactic"]["mean_sentence_length"],
            "source_clauses": b["syntactic"]["clauses_per_sentence"],
            "adapted_clauses": af["syntactic"]["clauses_per_sentence"],
            "source_words": a["original_word_count"], "adapted_words": a["adapted_word_count"],
            "word_diff_pct": a["word_diff_pct"], "whole_overlap": round(found["overlap"], 4),
            "stat_overlap": round(found["stat_overlap"], 4),
            "verbatim_paragraphs": found["verbatim_paragraphs"],
            "target_level": a["target_level"], "selected_level": a["selected_level"],
            "blocks": len(split_blocks(r["source_text"])[0]),
            "attempts_max": a["attempts"], "attempt_records": len(log),
            "sentence_repairs": len(reps), "repairs_accepted": sum(x["accepted"] for x in reps),
            "plain_repairs": sum(bool(x.get("plain")) for x in reps),
            "keywords": len(kw_rows), "kw_comma_gloss": counts["comma_gloss"],
            "kw_plain": counts["plain_restore"], "kw_untouched": counts["untouched"],
            "kw_missing": counts["missing"], "kw_gloss_flag_no_gloss": counts["gloss_flag_without_gloss"],
            "warnings": len(r["warnings"]), "elapsed_ms": r["summary_row"]["elapsed_ms"],
            "flags": ";".join(sorted(found["flags"])),
        })  # fmt: skip
    if metrics:
        with (run_dir / "stress_v13_100_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(metrics[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(metrics)
    (run_dir / "audit_findings.json").write_text(
        json.dumps({"failures": failures, "passages": findings}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8", newline="\n",
    )
    write_tables(run_dir, metrics, kw_all, findings, failures)
    print(f"audited {len(results)} passages, {len(failures)} failures -> {run_dir}")
    return 0


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_tables(run_dir, metrics, kw_all, findings, failures) -> None:
    n = len(metrics)
    lines = [f"# Stress run tables (n = {n} passages, {len(failures)} failures)\n"]
    lines.append("## Pre vs. post descriptive statistics\n")
    lines.append("| Measure | Source mean (SD) | Source median [IQR] | Source min–max | Adapted mean (SD) | Adapted median [IQR] | Adapted min–max | Paired Δ mean (SD) | Paired Δ median |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    pairs = [
        ("Composite CEFR score", "source_composite", "adapted_composite"),
        ("CEFR distance from A2+ (steps)", "source_dist_a2plus", "adapted_dist_a2plus"),
        ("B2–C2 content lemmas (n)", "source_high_vocab_n", "adapted_high_vocab_n"),
        ("B2–C2 content lemmas (%)", "source_high_vocab_pct", "adapted_high_vocab_pct"),
        ("Mean Zipf frequency", "source_zipf", "adapted_zipf"),
        ("Words per sentence", "source_wps", "adapted_wps"),
        ("Subordinate clauses per sentence", "source_clauses", "adapted_clauses"),
        ("Word count", "source_words", "adapted_words"),
    ]
    for label, s, a in pairs:
        sv, av = [m[s] for m in metrics], [m[a] for m in metrics]
        dv = [y - x for x, y in zip(sv, av) if x is not None and y is not None]
        ds, da, dd = describe(sv), describe(av), describe(dv)
        lines.append(
            f"| {label} | {fmt(ds['mean'])} ({fmt(ds['sd'])}) | {fmt(ds['median'])} [{fmt(ds['iqr'])}] | "
            f"{fmt(ds['min'])}–{fmt(ds['max'])} | {fmt(da['mean'])} ({fmt(da['sd'])}) | "
            f"{fmt(da['median'])} [{fmt(da['iqr'])}] | {fmt(da['min'])}–{fmt(da['max'])} | "
            f"{fmt(dd['mean'])} ({fmt(dd['sd'])}) | {fmt(dd['median'])} |"
        )
    lines.append("\n## CEFR band transition matrix (rows: source, columns: adapted)\n")
    src_levels = [l for l in GRANULAR_LEVELS if any(m["source_level"] == l for m in metrics)]
    out_levels = [l for l in GRANULAR_LEVELS if any(m["adapted_level"] == l for m in metrics)]
    lines.append("| Source \\ Adapted | " + " | ".join(out_levels) + " | Total |")
    lines.append("|---|" + "---|" * (len(out_levels) + 1))
    for sl in src_levels:
        row = [sum(1 for m in metrics if m["source_level"] == sl and m["adapted_level"] == ol) for ol in out_levels]
        lines.append(f"| {sl} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    totals = [sum(1 for m in metrics if m["adapted_level"] == ol) for ol in out_levels]
    lines.append("| Total | " + " | ".join(map(str, totals)) + f" | {n} |")

    lines.append("\n## Keyword retention and gloss outcomes\n")
    cats = ["comma_gloss", "plain_restore", "untouched", "gloss_flag_without_gloss", "missing"]
    lines.append("| Group | Keywords | " + " | ".join(cats) + " | Retention % |")
    lines.append("|---|---|" + "---|" * (len(cats) + 1))

    def kw_row(label, rows):
        c = Counter(k["outcome"] for k in rows)
        kept = len(rows) - c["missing"]
        pct = 100 * kept / len(rows) if rows else 0
        return f"| {label} | {len(rows)} | " + " | ".join(
            f"{c[x]} ({100 * c[x] / len(rows):.1f}%)" if rows else "0" for x in cats
        ) + f" | {pct:.1f} |"

    lines.append(kw_row("All keywords", kw_all))
    lines.append(kw_row("Single-word", [k for k in kw_all if not k["multi_word"]]))
    lines.append(kw_row("Multi-word", [k for k in kw_all if k["multi_word"]]))
    for lvl in ["A1", "A2", "B1", "B2", "C1", "C2", "unknown"]:
        rows = [k for k in kw_all if (k["cefr"] or "unknown").rstrip("+") == lvl]
        if rows:
            lines.append(kw_row(f"CEFR {lvl}", rows))

    lines.append("\n## Anomaly flag counts (passages flagged / n)\n")
    flag_counts = Counter(f for v in findings.values() for f in v["flags"])
    lines.append("| Flag | Passages | Examples |")
    lines.append("|---|---|---|")
    for flag, count in sorted(flag_counts.items(), key=lambda x: -x[1]):
        ex = [pid for pid, v in findings.items() if flag in v["flags"]][:4]
        lines.append(f"| {flag} | {count}/{n} | {', '.join(ex)} |")
    if failures:
        lines.append("\n## Pipeline failures\n")
        for pid, f in failures.items():
            lines.append(f"- {pid}: {f['error'] if isinstance(f, dict) else f}")
    el = describe([m["elapsed_ms"] / 1000 for m in metrics])
    if el:
        lines.append(
            f"\n## Runtime\n\nSeconds per passage: mean {el['mean']:.1f} (SD {el['sd']:.1f}), "
            f"median {el['median']:.1f}, IQR {el['iqr']:.1f}, range {el['min']:.1f}–{el['max']:.1f}; "
            f"total {sum(m['elapsed_ms'] for m in metrics) / 3.6e6:.2f} h."
        )
    (run_dir / "report_tables.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    sys.exit(main())
