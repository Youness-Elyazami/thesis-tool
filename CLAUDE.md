# STAT (Smart Text Adaptation Tool): rules for Claude

## What STAT is
STAT is an offline research instrument for an Applied Linguistics MA thesis. The teacher
stays in the loop. A local model (Ollama) rewrites a reading text and deterministic
spaCy/cefrpy/wordfreq checks measure it. The researcher reviews every text before
anyone uses it. There are three conditions: `control` (the source text, unchanged),
`experimental_without_i_plus_1` (rewritten to the chosen level) and
`experimental_i_plus_1` (the same rewrite, half a level higher).

## Frozen guardrails (never change)
- The tag `thesis-frozen-v1` (a71cdf2).
- Rehaul work (Stages 0 to 2) happens on the branch `rehaul`: commit and push
  `origin rehaul` there, never merge it into `master` unasked, and create no tag.
- Session 5 must not run on the Session 4b freeze commit `a7e5ec0`. It waits for a new
  freeze commit after Rehaul Stage 2, to be recorded here. Any later `src/` change needs
  new check runs into new folders.
- The CEFR composite weights, cut-offs and calibration shift.
- Model options: temperature 0.15, seed 42.
- The three conditions. The control condition stays word for word.
- The model attempt cap (`MAX_ATTEMPTS` in `src/thesis_tool/adapter.py`).
- Never edit or delete rows in `data/study_records.db`. New columns are nullable, so old
  rows still open and export.
- Never overwrite a folder under `benchmarks/results/`. Always pass a new `--out-dir`.

## How to work
- Keep the rewriting prompt lean. Prefer deterministic checks to more prompt text.
- Explain results in plain English to a linguist, not in programmer terms.
- Run `uv run pytest` before every commit (the full suite takes about 10 minutes).
  Never delete, skip or weaken a test to get green.
- Commit to `master`, push `origin master` (rehaul work: `rehaul`, see above), never force-push.

## Terms (all documents and labels)
- "epistemic grounding": only for modals, hedges and negation.
- "clause linkage": for subordination and sentence splitting.
- "input exposure" or "frequency", never "entrenchment".
- "broken fixed expression", never "broken frame".

## Environment
- Windows 11 desktop, RTX 3070, 16 GB RAM, local Ollama with `qwen3.5:9b`.
- In every `RUN_INFO.json` record server "local" and operating system "Windows 11",
  plus commit, Ollama version (`/api/version`), model digest (`/api/tags`), model
  options, date and the GPU/CPU split from `ollama ps`.
- `STAT_OLLAMA_URL` must be unset or point to this computer. If it points elsewhere,
  clear it for the session and tell the user.
- `data/study_records.db` holds the researcher's test rows. Keep an untouched backup
  outside the repository. Open it read-only (`?mode=ro&immutable=1`) for checks; never
  use it for tests or trial runs, use a temporary copy.
- Every text read or write in scripts uses `encoding="utf-8"`. Files that get a checksum
  or go to TAALES, TAALED or PSPP also use `newline="\n"` and no byte-order mark.
- Set `PYTHONUTF8=1` when running commands. Use commands that work in the current
  Windows shell.
- Before a long run, remind the user to turn off sleep. Never change power settings.

## Benchmarks
- `scripts/run_stress.py --limit 15 --condition "Experimental i+1" --target-level A2
  --model qwen3.5:9b --out-dir benchmarks/results/<new_name>` is the 15-passage
  development check. Always pass `--target-level A2`: the default A2+ becomes B1 in
  the i+1 condition. The same command resumes an interrupted run.
- These runs are development checks, not thesis evidence: STAT was tuned on this corpus.

## METHODOLOGY RECORD (docs/methodology_rationale.md)
Write one defense-ready entry for every design, linguistic and statistical choice. No
changelog notes. Use exactly these five labels:
- **Decision:** what changed, with the exact rule, value or formula.
- **Problem / Evidence:** the bug, export row or benchmark finding that triggered it,
  with file, row or commit; otherwise "No direct evidence; preventive choice".
- **Rationale:** the pedagogical, SLA or statistical reason it fits a
  teacher-in-the-loop, quasi-experimental MA instrument.
- **Alternatives rejected & why:** each option and why it was not chosen; say whether
  it was tested or rejected by reasoning alone.
- **Trade-offs, assumptions & pooling impact:** limitations; whether each value is an
  empirical finding or an a priori heuristic; whether texts and scores from before and
  after the change can be pooled.
Never invent a citation, test or number. Cite only sources in the project's reference
list or ones opened and checked in the session, otherwise "[citation needed]". Mark a
replaced paragraph as superseded, with the date, so the document never contradicts itself.

## Finish rules (every session)
- Clean up duplicated and dead code in what you touched; leave unrelated modules alone.
- `uv run pytest` green. If a task deliberately changes a tested behaviour, update that
  test and list it.
- Then write the METHODOLOGY RECORD entries and update `docs/limitations.md`.
- Commit cleanly and push. If tests are red or the push is rejected, do not push; say so.
- End with a plain-English summary: test counts, results, defaults chosen, negative
  results and trade-offs. Never claim an improvement the numbers do not show.
