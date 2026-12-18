# s2_measurement_change: rating "data" as written

Session 2, Part B (18 December 2026). No model was run: these files profile the 100
source passages of `benchmarks/data/b2_stress_100.json` with STAT's offline profiler.
Development evidence only; STAT was tuned on this corpus.

| File | What it holds |
|---|---|
| `lemma_form_audit.csv` | Every content word of the 100 sources whose spaCy lemma is at least ten times rarer than the form in the text (Zipf difference >= 1.0): 29 words, with both levels and the decision. |
| `profiles_before.jsonl` | Composite, level and rated words per source, code of commit `cdecb77` (before the change). |
| `profiles_after.jsonl` | The same with the `FORM_RATED` exception (Session 2, commit 2). |
| `changes.csv` | Every source whose composite or level changed, with the reason. |
| `profiles_general_rule.jsonl`, `changes_general_rule.csv` | The rejected general rule (every much rarer lemma replaced by the form), for comparison. |

Results:

- Exception rule: 29 of 100 sources changed composite, by -0.03 to +0.01 (mean -0.014).
  No source changed level. Every change is explained by a listed word.
- General rule: 43 of 100 changed composite, none changed level, but it rated
  *underlying* and *antibodies* A1, *statistics* B2 instead of *statistic* B1, and
  *according* by its form; these are the unexpected changes that ruled it out.
- `profiles_before.jsonl` differs from the source composites stored in
  `stress_v13_100` (commit `c8c4c3d`, 7 December) by 0.01 for 4 passages
  (STRESS-014, -020, -036, -063). That drift comes from profiler changes made
  before this session, not from this change.

Commands (each refuses to overwrite a file):

    uv run python scripts/measurement_change.py profile benchmarks/results/s2_measurement_change/profiles_before.jsonl
    uv run python scripts/measurement_change.py profile benchmarks/results/s2_measurement_change/profiles_after.jsonl
    uv run python scripts/measurement_change.py profile --rule general benchmarks/results/s2_measurement_change/profiles_general_rule.jsonl
    uv run python scripts/measurement_change.py audit benchmarks/results/s2_measurement_change
    uv run python scripts/measurement_change.py compare benchmarks/results/s2_measurement_change
    uv run python scripts/measurement_change.py compare benchmarks/results/s2_measurement_change --after profiles_general_rule.jsonl --name changes_general_rule

Environment: Windows 11, local computer, Python profiler only (no Ollama call).
