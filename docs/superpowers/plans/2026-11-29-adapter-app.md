# Adapter and Web App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Two-step web UI that diagnoses a text, adapts it with a local SLM under experimental controls, and logs behaviour.

**Architecture:** `profiler.py` stays deterministic and offline. `adapter.py` holds prompts, Ollama calls and verification (client injected). `storage.py` is append-only SQLite + CSV. `app.py` wires routes and Jinja2 templates.

**Tech Stack:** FastAPI, Jinja2, `ollama` client, spaCy, SQLite (WAL), pytest.

## Global Constraints

- Model `qwen3.5:4b`, `temperature=0.2`, JSON schema output, thinking off, fixed seed.
- Jargon: content lemma with Zipf < 3.5 (PROPN and stopwords excluded); CEFR plays no part.
- Word-count parity: `abs(adapted - original) <= 12% of original`; at most one retry.
- Gloss a protected keyword (1-2 times) only if its CEFR level is above the resolved target level.
- Conditions: `control`, `untargeted_adaptation`, `i_plus_1_targeted`.
- Rows are appended, never updated. `data/study_records.db`, `/admin/export.csv`.
- `pathlib`, `encoding="utf-8"`, models loaded once. `uv run pytest`. No commits.

## Decisions

| Open point | Decision |
|---|---|
| `control` condition | No SLM call; source returned unchanged and logged |
| `untargeted_adaptation` with keywords or i+1 | Both cleared before prompting, with a warning |
| Keyword absent from source | Warned; left out of prompt and survival check |
| Keyword level | Highest cefrpy level among its content words; names unrated (no gloss) |
| Word count | Whitespace tokens containing a letter or digit |
| Source length | At most 1500 words (fits `num_ctx` 8192) |
| Retry | Once, on length out of bounds, unusable JSON, verbatim copy or lost keyword; best attempt = not a copy, most keywords kept, closest length |
| Ollama down | `/analyze` shows offline diagnosis with a warning; `/adapt` returns 503 |
| Reading data | "Start timed reading" hides everything but the adapted text; `POST /reading` appends a row |
| `interaction_count` | Clicks/taps on the reading pane; no visual highlighting (avoids input enhancement) |

## Review Focus

1. Ollama not running or model not pulled → readable message, no traceback.
2. Model returns prose or invalid JSON → one retry, then 502.
3. Keyword inflected or hyphenated in text → still matched.
4. HTML or formula-like text in input → escaped in pages and CSV.
5. Empty or oversized text, bad level/condition/participant ID → 422, nothing logged.

### Task 1: Frequency-only jargon

**Files:** `profiler.py`, `tests/test_diagnosis.py`, `docs/methodology_rationale.md`

- [ ] Failing tests: C1 word with Zipf ≥ 3.5 is not jargon; A2/B1 word with Zipf < 3.5 is.
- [ ] Filter on `zipf >= JARGON_ZIPF` only; run tests; align doc wording.

### Task 2: Adapter

**Files:** `adapter.py`, `profiler.py` (add `parse(text) -> Doc`), `tests/test_adapter.py`

**Produces:** `parse_keywords(raw) -> list[str]`, `word_count(text) -> int`, `Adapter(profiler, client).analyze(text) -> Analysis`, `.adapt(text, selected_level, i_plus_1, keywords, condition) -> AdaptationResult`, `OllamaUnavailable`, `InvalidModelOutput` (both `AdapterError`).

- [ ] Failing tests (fake client): analysis merge and keyword verification; offline fallback; level gating; inflection/hyphen matching; parity bounds and single retry; invalid JSON; control passthrough.
- [ ] Implement; run tests.

### Task 3: Storage, app, templates

**Files:** `storage.py`, `app.py`, `templates/{base,index,analysis,result}.html`, `tests/test_app.py`

**Produces:** `StudyStore(path).append(record: dict) -> int`, `.get(id)`, `.export_csv() -> str`; `create_app(profiler=None, client=None, db_path=None) -> FastAPI`.

- [ ] Failing tests: routes, validation, logging fields, WAL, append-only reading rows, CSV escaping.
- [ ] Implement; run tests.

### Task 4: Rationale and verification

- [ ] Append rationale paragraphs; run `uv run pytest`; drive the UI in a browser with a stub model.
