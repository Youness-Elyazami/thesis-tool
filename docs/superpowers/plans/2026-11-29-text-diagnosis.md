# Text Diagnosis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Diagnose an English text's granular CEFR level, syntactic complexity and jargon before adaptation.

**Architecture:** Extend `LexicalProfiler` with `diagnose(text)`; `profile()` keeps its contract (parser disabled there). Scoring and level arithmetic are pure module functions.

**Tech Stack:** spaCy `en_core_web_sm` (tagger + parser), cefrpy, wordfreq, Pydantic, pytest.

**Spec:** the upgrade request (rules copied below).

## Global Constraints

- Levels: `A1, A1+, A2, A2+, B1, B1+, B2, B2+, C1, C1+, C2`.
- Content words: `NOUN, VERB, ADJ, ADV`; exclude stopwords, punctuation, numbers, URLs, emails, `PROPN`.
- Jargon: content lemma with Zipf < 3.5 or level C1/C2.
- Clause labels: `mark, advcl, relcl, ccomp, xcomp`, per sentence; a `mark` and its clause verb count once.
- Load models once; offline; no SLM code.
- `profile()` accepts all 11 levels; `C2+` and unknown strings raise `ValueError`. `uv run pytest`.
- No commits unless the user asks.

## Interpretations

| Open point | Decision |
|---|---|
| Distribution and mean Zipf | Over unique (lemma, POS) pairs |
| Jargon entries | One per lemma, rarest first, ties alphabetical |
| Sentences | Parsed per blank-line paragraph; sentences with no words ignored |
| Sentence length | Tokens except punctuation and whitespace |
| Tree depth | Root = 1; deepest word token per sentence, then mean |
| Passives | Distinct heads of `nsubjpass, csubjpass, auxpass`, per sentence |
| Complex nominals | Share of non-`compound` NOUNs with an `amod, compound, poss, prep, relcl, acl, appos, nmod` child |
| Score scale | 1.0 (A1) to 6.0 (C2); granular step = nearest 0.5, ties up |
| Composite | 0.6 lexical + 0.4 syntactic, then calibrated: +0.5 phased in linearly from 1.25 to 2.25, capped at 6.0 |
| Half-level baseline | `X+` covers and targets like `X` (words have whole levels) |
| Baseline `C2` | Full coverage, no targets |
| Calibration samples | A1–C1 samples in `tests/test_diagnosis.py` are tuning data, not evidence of accuracy |
| No words | Scores and level are `None` |
| Words but no content words | Lexical score 1.0 |
| `selected=None, i_plus_1=False` | Detected level |
| Step above C2 | C2 |

Scoring anchors (value at score 1.0 → value at score 6.0, linear, clipped). Heuristic, not validated against a graded corpus:

| Component | 1.0 | 6.0 | Weight |
|---|---|---|---|
| Mean CEFR value of lemmas | 1.2 | 3.8 (first draft 4.2 rated the B2 sample B1+) | lexical 0.7 |
| Mean Zipf | 5.6 | 3.6 | lexical 0.3 |
| Mean sentence length | 5 | 30 | syntactic 0.35 |
| Clauses per sentence | 0 | 3 | syntactic 0.25 |
| Tree depth | 3 | 9 | syntactic 0.25 |
| Complex nominal ratio | 0.1 | 0.8 | syntactic 0.10 |
| Passives per sentence | 0 | 0.6 | syntactic 0.05 |

## Review Focus

1. Empty, whitespace or punctuation-only text → level `None`, zeros, no crash.
2. Only function words / proper nouns → lexical score 1.0, no jargon.
3. Headings and paragraphs without final punctuation → not merged into one sentence.
4. Repeated rare word → one jargon entry with all surface forms.
5. Proper nouns, numbers, URLs → never jargon.

---

### Task 1: Level scale and target helper

**Files:** Modify `src/thesis_tool/profiler.py`; Test `tests/test_diagnosis.py`

**Produces:** `GRANULAR_LEVELS: tuple[str, ...]`, `level_from_score(score: float) -> str`, `resolve_target_level(detected_level: str, selected_level: str | None, i_plus_1: bool) -> str`

- [ ] Failing tests: all 11 levels, boundaries, clipping; the three spec cases, ceiling, invalid level raises `ValueError`.
- [ ] Run, see import failure; implement; run green.

### Task 2: Lexical metrics

**Produces:** `LexicalMetrics(content_lemmas, cefr_distribution, cefr_distribution_pct, mean_zipf, jargon_candidates: list[TargetWord])`, `LexicalProfiler.diagnose(text: str) -> TextDiagnosis` with `total_tokens, content_tokens, lexical`

- [ ] Failing tests: distribution, mean Zipf, jargon rules, Review Focus 1, 2, 4, 5.
- [ ] Run red; implement (share the content-token filter with `profile`); run green.

### Task 3: Syntactic metrics

**Produces:** `SyntacticMetrics(sentence_count, mean_sentence_length, clauses_per_sentence, mean_tree_depth, passives_per_sentence, complex_nominal_ratio)`, `TextDiagnosis.syntactic`

- [ ] Failing tests: hand-checked parses per metric, Review Focus 3.
- [ ] Run red; load spaCy with the parser, disable it in `profile`; implement; run green.

### Task 4: Composite level

**Produces:** `TextDiagnosis.lexical_score, syntactic_score, composite_score, overall_level` (all `| None`)

- [ ] Failing tests: weighting, graded texts ordered and in range, empty text.
- [ ] Run red; implement with the anchors above; run green.
