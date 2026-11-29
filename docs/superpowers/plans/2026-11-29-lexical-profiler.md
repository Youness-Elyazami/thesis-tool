# Lexical Profiler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Offline lexical profiler that reports baseline coverage and ranked i+1 target words for an English text.

**Architecture:** One module. A `LexicalProfiler` class owns the spaCy pipeline and `CEFRAnalyzer`; `get_profiler()` caches one instance for later use as a FastAPI lifespan dependency. No SLM code.

**Tech Stack:** spaCy `en_core_web_sm`, cefrpy, wordfreq, Pydantic, pytest.

**Spec:** the Module 1 request (domain and edge-case rules, copied below).

## Global Constraints

- Input: raw English text and baseline in `A1, A2, B1, B2, C1`; anything else raises `ValueError`.
- Content words: `NOUN, VERB, ADJ, ADV`; exclude stopwords, punctuation, numbers, spaces, `PROPN`.
- Lowercase lemma; cefrpy level 1=A1 … 6=C2; `zipf_frequency(lemma, "en")`.
- OOV: Zipf >= 5.0 → A1/A2 band, 4.0–4.99 → B1/B2, < 4.0 → C1/C2; `is_inferred=True`.
- Targets: unique lemmas exactly one level above baseline, Zipf descending.
- Load models once; no network at run time.
- No commits unless the user asks.

## Interpretations

| Open point | Decision |
|---|---|
| OOV band → single level | Upper level: A2, B2, C2 (never overstates coverage; C1 learners still get C2 targets) |
| POS-dependent levels | Look up with the base tag of the spaCy POS (`NN`, `VB`, `JJ`, `RB`); average level if cefrpy lacks that POS |
| `total_tokens` | All tokens except punctuation and whitespace |
| Density | Target-level content tokens / content tokens (token-based) |
| No content tokens | Both percentages `0.0` |
| Numbers | `NUM` is outside the POS list; also drop any token containing a digit |
| Lemma at target level under two POS | One entry; `pos` from first target occurrence; surface forms from target-level occurrences only, lowercased |
| Zipf ties | Lemma alphabetical |

## Review Focus

1. Empty or whitespace-only text → zeros, no division error.
2. Same lemma repeated or inflected → one target entry, all surface forms, density counts every token.
3. Digit-bearing tokens (`3rd`, tagged ADJ) → excluded.
4. Non-words and misspellings → no crash, inferred C2, ranked last.
5. Same lemma with different level per POS (`water` noun A1, verb B2) → only the matching occurrences count.

---

### Task 1: Profiler module

**Files:**
- Create: `src/thesis_tool/profiler.py`
- Test: `tests/test_profiler.py`

**Interfaces:**
- Produces:
  - `infer_level_from_zipf(zipf: float) -> CEFRLevel`
  - `TargetWord(lemma: str, surface_forms: list[str], pos: str, cefr_level: str, zipf_score: float, is_inferred: bool)`
  - `ProfileResult(total_tokens: int, content_tokens: int, baseline_coverage_pct: float, i_plus_1_density_pct: float, target_words: list[TargetWord])`
  - `LexicalProfiler().lookup(lemma: str, pos: str) -> tuple[CEFRLevel, float, bool]` (level, zipf, is_inferred)
  - `LexicalProfiler().profile(text: str, baseline: str) -> ProfileResult`
  - `get_profiler() -> LexicalProfiler` (cached)

- [ ] **Step 1:** Write `tests/test_profiler.py`: levels A1–C2 lookup, targets per baseline A1–C1, Zipf band boundaries, real OOV words, empty/proper-noun input, Review Focus items, invalid baseline, singleton.
- [ ] **Step 2:** `uv run pytest` → fails, `thesis_tool.profiler` missing.
- [ ] **Step 3:** Implement the interfaces; load spaCy with `exclude=["parser", "ner"]`; level conversion via `CEFRAnalyzer.get_word_pos_level_CEFR(..., avg_level_not_found_pos=True)`.
- [ ] **Step 4:** `uv run pytest` → all pass.
