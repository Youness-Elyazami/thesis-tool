# STAT 100-Passage Stress Test: `Experimental i+1`, B2 → A2+, `qwen3.5:9b`

**Run:** `stress_v13_100` · **Pipeline commit:** `c8c4c3d` (frozen: `src/` unchanged for the whole run, verified before and after) · **Date:** 2026-12-07
**Data:** `benchmarks/data/b2_stress_100.json` · **Per-passage table:** `stress_v13_100_metrics.csv` · **Raw telemetry:** `results.jsonl` / `stress_full_audit.json` · **Flag evidence:** `audit_findings.json`
**Scripts:** `scripts/run_stress.py` (runner), `scripts/audit_stress.py` (forensic audit, statistics, tables)

---

## 1. Summary

All 100 passages ran with no crashes or timeouts. Mean time was 24.2 s per passage (0.67 h in total).

- **Simplification:** large and consistent. The composite CEFR score fell from 3.81 to 2.78 (paired Δ −1.03, d<sub>z</sub> = −3.8). Words per sentence fell from 19.6 to 11.1. B2–C2 vocabulary fell from 13.8% to 6.4%.
- **Target attainment:** poor. Only **41/100** texts reached the A2+ band or below (38 at A2+, 3 at A2). **56/100 stayed at B1** and 3 at B1+.
- **Keywords:** 380/400 (**95.0%**) survived. 20 keywords were lost in 18 passages, and multi-word keywords were lost at almost the same rate as single words (5.3% vs 4.7%).
- **Glosses:** only 20 keywords (5.0%) carried a comma gloss. Of 20 glosses, 4 are clearly defective in the delivered text (wrong sense, dictionary copy, malformed punctuation, garbled chain).
- **Integrity bugs:**
  - one keyword was logged as comma-glossed with no gloss in the text, which corrupts `comma_glossed_items`;
  - one passage still contains two verbatim paragraphs;
  - 2/100 carry false-positive "instruction leak" alerts;
  - 45/100 lost the source's paragraph structure.

The four highest-priority problems are listed in §6. In order: target attainment (B1), keyword loss in repairs (B2), false gloss logging (B3), and glosses copied from the dictionary or given the wrong sense (B4).

---

## 2. Method

### 2.1 Corpus (`b2_stress_100.json`)

- **Passages:** 100 original expository passages written for this test, across 8 domains: Science 14, Environment 13, Technology 13, Health 13, Psychology 12, Economics 12, Culture 12, History 11.
- **Length and structure:**
  - Each passage has 402–455 words (mean 417.0, SD 10.0) in 4 paragraphs of 63–152 words, separated by `\n\n`.
  - STAT's block splitter divides every passage into 2 blocks of at most 242 words.
  - So the "no block over 400 words" rule holds for both paragraphs and model blocks.
- **Profile, verified with STAT's profiler before the run:** 64 passages measure B2 and 36 measure B1+ (composite 3.54–4.17), all within the required B1+–B2+ range.
- **Keywords:**
  - 4 per passage, 400 in total, chosen for thematic centrality: each is a concept a reader needs to follow the passage's main argument. Each has a `selection_rationale`.
  - 207 are multi-word phrases and 193 single words.
  - STAT's own CEFR tags (`Adapter._keyword_level`): A1 25, A2 53, B1 133, B2 83, C1 21, C2 71, unknown 14. The unknowns are mostly names and technical terms such as *Gutenberg* and *CRISPR*.
- **STAT's built-in selector:**
  - STAT has a Step 1 suggester, `Adapter.analyze`. It merges `qwen3.5:4b`'s "discipline or advanced terms" with the profiler's rarest-first jargon list.
  - It ranks terms by rarity and discipline, not by how central they are to the argument, so it served as a cross-check rather than the selector.
  - It independently proposed **251/400 (62.8%)** of the thematic keywords. The result is recorded per keyword as `stat_selector`.

### 2.2 Pipeline run

- **Code path:** each passage went through `run_benchmark.run_passage`, the same `Adapter.analyze` then `Adapter.adapt` path as the web UI, with every Diagnosis-drawer item left on "auto".
- **Settings:** condition `experimental_i_plus_1`, selected level **A2**, effective target **A2+**. STAT's i+1 condition raises the target one step above the selected level, exactly as in the `v10test1` UI run.
- **Saving:** each result was appended to `results.jsonl` and the running JSON was rewritten atomically after every passage.
- **Configuration note:** a first full run passed A2+ as the *selected* level, which gave an effective target of **B1**. That run is kept separately as `../stress_v13_100_targetB1/` and summarised in Appendix A. It is not the A2+ result.

### 2.3 Audit

`audit_stress.py` recomputes every check independently of STAT's own flags:

- **Leaks:** STAT's `instruction_leak`, plus an independent prompt-wording regex.
- **Overlap:** 4-gram Jaccard overlap for the whole text, plus each source paragraph's best match in the output.
- **Keywords:** each keyword is re-detected in the final text and its gloss re-extracted.
- **Gloss shape:** clause, length, words above the ceiling, stacked glosses.
- **Punctuation:** malformed marks, including the spaced form `, .`.
- **Structure:** paragraph count, duplicate sentences, sentences lost per paragraph, keyword placement per paragraph, the block of each repair.
- **Alert consistency:** each warning is checked against the final text.
- **Drift:** CEFR level, word count and sentence length.

Each flag class was inspected by hand on the failing passages before it was classified as a bug or as an audit artefact.

---

## 3. Pre vs. post statistics (n = 100, paired)

| Measure | Source mean (SD) | Source median [IQR] | Source min–max | Adapted mean (SD) | Adapted median [IQR] | Adapted min–max | Paired Δ mean (SD) | Δ median | d<sub>z</sub> |
|---|---|---|---|---|---|---|---|---|---|
| Composite CEFR score | 3.81 (0.13) | 3.81 [0.20] | 3.54–4.17 | 2.78 (0.26) | 2.79 [0.39] | 2.18–3.56 | −1.03 (0.27) | −1.01 | −3.81 |
| CEFR distance from A2+ (steps) | 2.64 (0.48) | 3 [1] | 2–3 | 0.59 (0.60) | 1 [1] | −1–2 | −2.05 (0.76) | −2 | −2.70 |
| B2–C2 content lemmas (n) | 22.11 (5.79) | 21.5 [6.0] | 10–43 | 9.37 (5.24) | 9.0 [6.75] | 2–34 | −12.74 (5.68) | −13 | −2.24 |
| B2–C2 content lemmas (%) | 13.79 (3.37) | 13.62 [3.83] | 6.06–23.63 | 6.39 (3.07) | 5.94 [4.31] | 1.44–18.18 | −7.40 (3.27) | −7.49 | −2.26 |
| Mean Zipf frequency | 4.81 (0.08) | 4.82 [0.10] | 4.57–4.97 | 5.06 (0.09) | 5.06 [0.14] | 4.83–5.25 | +0.25 (0.08) | +0.25 | +3.13 |
| Words per sentence | 19.57 (1.34) | 19.56 [1.82] | 15.41–23.00 | 11.09 (2.25) | 10.68 [2.13] | 6.44–20.70 | −8.48 (2.67) | −8.64 | −3.18 |
| Subordinate clauses / sentence | 1.20 (0.27) | 1.15 [0.36] | 0.76–2.19 | 0.61 (0.24) | 0.57 [0.34] | 0.17–1.48 | −0.59 (0.28) | −0.60 | −2.11 |
| Total word count | 416.97 (10.03) | 416.5 [13.75] | 402–455 | 406.61 (41.15) | 405.5 [38.5] | 320–616 | −10.36 (40.05) | −12 | −0.26 |

d<sub>z</sub> is the paired effect size: mean Δ divided by SD Δ. The B2–C2 measures count distinct content lemmas at B2, C1 and C2, as a share of all distinct content lemmas. "CEFR distance" counts steps on STAT's 11-step scale; negative values are below A2+.

### 3.1 CEFR band transitions

| Source \ Adapted | A2 | A2+ | B1 | B1+ | Total |
|---|---|---|---|---|---|
| B1+ | 2 | 13 | 20 | 1 | 36 |
| B2 | 1 | 25 | 36 | 2 | 64 |
| **Total** | **3** | **38** | **56** | **3** | **100** |

Target reached (A2+ or below): **41/100**. Starting from B1+ did not help much: 15/36 reached the target, against 26/64 from B2.

---

## 4. Keyword retention and gloss outcomes (400 keywords)

| Group | n | Comma gloss | No-gloss fallback (`plain`) | Untouched | Gloss flag, no gloss | Missing | Retention |
|---|---|---|---|---|---|---|---|
| **All** | 400 | 20 (5.0%) | 6 (1.5%) | 353 (88.2%) | 1 (0.2%) | 20 (5.0%) | **95.0%** |
| Single-word | 193 | 8 (4.1%) | 4 (2.1%) | 171 (88.6%) | 1 (0.5%) | 9 (4.7%) | 95.3% |
| Multi-word | 207 | 12 (5.8%) | 2 (1.0%) | 182 (87.9%) | 0 | 11 (5.3%) | 94.7% |
| CEFR A1 | 25 | 0 | 0 | 25 (100%) | 0 | 0 | 100% |
| CEFR A2 | 53 | 0 | 0 | 50 (94.3%) | 0 | 3 (5.7%) | 94.3% |
| CEFR B1 | 133 | 6 (4.5%) | 3 (2.3%) | 117 (88.0%) | 0 | 7 (5.3%) | 94.7% |
| CEFR B2 | 83 | 10 (12.0%) | 1 (1.2%) | 66 (79.5%) | 1 (1.2%) | 5 (6.0%) | 94.0% |
| CEFR C1 | 21 | 0 | 1 (4.8%) | 18 (85.7%) | 0 | 2 (9.5%) | 90.5% |
| CEFR C2 | 71 | 4 (5.6%) | 1 (1.4%) | 64 (90.1%) | 0 | 2 (2.8%) | 97.2% |
| Unknown | 14 | 0 | 0 | 13 (92.9%) | 0 | 1 (7.1%) | 92.9% |

How to read this table:

- **"Untouched"** means the keyword survived as written and no gloss was asked for. "Missing" means it is absent from at least one block whose source contained it; this is STAT's survival rule.
- **First occurrence:** in 5 of the 20 missing cases the keyword was lost at its *first* occurrence but survives later (STRESS-020 *eruptions*, -037 *diseases*, -043 *intelligence*, -075 *obesity*, -092 *invasive species*). The i+1 exposure is lost where it matters most, so these count as losses.
- **Exposure:** 17/100 passages lost at least one keyword *occurrence* inside a block that still kept the keyword. STAT does not report this, but it reduces exposures for incidental learning.
- **Gloss rate:** glosses are rare by design. With drawer items on "auto", STAT glosses only a dropped keyword that sits above the target band when it is restored (`_recoverable`, `adapter.py:1771`). A1/A2 keywords are never glossed. The i+1 condition therefore delivers almost no elaboration unless the researcher chooses "comma" in the drawer.

---

## 5. Bug and anomaly taxonomy

Counts are passages out of 100 in the A2+ run. Line numbers refer to `src/thesis_tool/adapter.py` at `c8c4c3d` unless stated otherwise.

### B1. Target band not reached: 59/100 (P1)
- **What happens:** 56 texts measure B1 and 3 measure B1+. Example: STRESS-002 (B2 → B1). The B1 outputs average **11.7 words per sentence** and **11.1 distinct B2–C2 lemmas**, against **9.9 / 6.4** for the texts that reached A2+.
- **Root causes:**
  1. **The attempt budget is spent on an unpassable check.** `MAX_ATTEMPTS = 2` (l.84). The `lexis` check (l.~1700–1725) demands zero above-target non-keyword lemmas, and it failed in **200/200** final block attempts. Every block therefore uses its whole budget and stops after attempt 2, whatever the quality of the text.
  2. **The length ceiling admits B1 syntax.** `MAX_SENTENCE_LENGTH["A2+"] = 12.0` (l.132), but the texts that reached A2+ average about 10 words per sentence.
  3. **Retry feedback names at most 15 words** (`MAX_FEEDBACK_WORDS`, l.174, used at l.1721). B1 outputs keep about 30 above-target lemmas, so two attempts cannot address them all.
  4. **The checks are asymmetric.** `_undershoot` (l.565) penalises a text that comes out *too easy*. The `cefr` check (l.1743) only requires the text to be easier than the source, not to reach the target band. Nothing rejects a B1 text for an A2+ target.
  5. **Sentence length oscillates.** Of 101 blocks that were too long on attempt 1, 41 came back too choppy on attempt 2: the 9.5–12 word window (l.129/132) is narrow.
- **Recommendations:**
  - Add a band-attainment check (adapted level ≤ target) that ranks above `lexis`.
  - Lower the A2+ length ceiling to about 11.
  - Give the attempt budget to blocks that are still above the target rather than a flat 2.
  - Name the hardest 15 words first, then the rest, on the next attempt.

### B2. Keyword loss in repairs and ranking: 18/100 passages, 20 keywords (P1)
- **Failed repairs:** 60 sentence repairs ran. 42 were accepted, 6 of them through the new no-gloss fallback. The 18 rejections were:
  - **8 × `changed the number of sentences (expected 2)`** (`_check_repair`, l.2148), all in two-sentence windows. The model merged or split the pair, and strict equality rejected a reply that had restored the keyword. Examples: STRESS-018 *ethical concerns*, -027 *fossil fuels*, -032 *trade routes*, -082 *resistant bacteria*, -090 *regulation*.
  - **6 × `no keyword restored`** (l.2162). Examples: STRESS-031 *Reformation*, -071 *lifestyle changes*, -075 *obesity*.
  - **3 × `too long`** and **1 × `malformed punctuation`**. Examples: STRESS-006 *renewable energy*, -048 *intrinsic motivation*, -066 *community identity*.
- **Partial window acceptance:** `if not any(...)` (l.2159) accepts a window repair that restores only *one* of its keywords. In STRESS-092, a window carrying *invasive species* and *native species* was accepted with only the second restored, and the first was left missing.
- **Ranking:** `near_copy` ranks above `-len(self.missing)` (l.407–408). In STRESS-058 block 2, attempt 2 kept *housing supply* but was a near copy, so attempt 1, which had lost it, was delivered. The ordering is deliberate (the BENCH-11 rationale, enforced by a test), but here it cost a keyword.
- **Invalid JSON:** an invalid reply (l.1873–1880) uses up one of the two attempts. It happened 4 times.
- **Recommendations:**
  - Accept a window repair whose sentence count is off by ±1 when every keyword in it is restored and the echo check passes.
  - Require *all* of a window's keywords before accepting it, and retry the remainder alone.
  - Do not count invalid replies against `MAX_ATTEMPTS`.
  - Rank a near copy that keeps the keywords above a simplified text that has lost them, at least for i+1 target keywords.

### B3. Keyword logged as comma-glossed with no gloss: 1/100 (STRESS-025; STRESS-076 in the B1 run) (P1, research-data integrity)
- **Example:** in STRESS-025, *manufacturing* was restored by an accepted sentence repair *without* the requested gloss. It still counts as "recovered", so it is logged in `glossed_keywords`/`comma_glossed_items` and the warning "Dropped above-target keywords: … restored with an explanation" fires.
- **Root cause, step by step:**
  1. `_check_repair` checks a gloss's words only *if a gloss is found* (`hard = gloss and …`, l.2152). It never requires a gloss to exist when `report.glossed` is true.
  2. `_rewrite` then counts the keyword in `restored` (l.1885). The no-gloss fallback added in `c8c4c3d` is excluded there, but this path is not.
  3. `adapt` sets `report.glossed = True` (l.1421) and raises the warning (l.1424).
  4. `app.py` l.200–204 logs the keyword as glossed.
- **Recommendation:** in `_check_repair`, reject a repair (reason "gloss missing") when a gloss was requested and `_gloss_of` finds none, so that the existing fallback restores the keyword plainly. Alternatively, compute `recovered` from glosses actually detected in the final text, never from requests.

### B4. Glosses copied from WordNet or given the wrong sense: 3/100 (P1)
- **Examples:**
  - STRESS-040: "Campaigners, *a politician who is running for public office*," which is the wrong sense for suffrage campaigners;
  - STRESS-047: "eyewitness testimony, *a solemn statement made under oath*,";
  - STRESS-056: "sustainable tourism, *the business of providing services to tourists*," which glosses only the head noun.
- **What STAT did:** all three raised STAT's "copies the WordNet definition" warning, and all three were still delivered.
- **Root cause:**
  - The recovery feedback puts the WordNet definition straight into the retry (`_restore_feedback`, l.1798–1815: "(meaning: {sense.definition})"), and the model copies it word for word.
  - For multi-word keywords the resolved sense can belong to the head noun, as in *tourism*, or to a wrong synset, as in *campaigner* → candidate.
  - The `dictionary` failure (l.1666) ranks low in `score`, and the budget is spent, so the copy is kept.
- **Recommendations:**
  - Never pass the definition text into the feedback; pass only the sense label or domain, which the analysis prompt already avoids.
  - For multi-word keywords, skip sense-pinned glossing when the WordNet sense covers only the head noun.

### B5. Malformed glosses in delivered text: 7/100 flagged, 4 clearly defective (P2)
- **Spaced punctuation:** STRESS-090 contains "volatility, sudden and large changes in price, . The cost…". `MALFORMED_MARKS` (l.185) matches `,.` but not `, .`, so neither the repair check nor the audit regex catches it.
- **Garbled chain:** STRESS-030 contains "…a cashless society, no paper or coins, everyone can use banks, financial inclusion, poor people get help." `_repair_shape` allows up to `2·glossed + 1` extra commas (l.648), so the chain passes.
- **Finite clause:** STRESS-040's gloss contains "is" (see B4).
- **Hard words:** STRESS-047 (*solemn* C1, *oath* B2) and STRESS-076 (*trick* B2).
- **Root cause:** gloss *shape* and *ceiling* checks run only on sentence repairs (`_check_repair`/`_repair_shape`, l.2122/635). Glosses written during a full rewrite are checked only by `_verify` (l.1653–1675), for presence, dictionary copying and leaks.
- **Mild cases:** STRESS-006 and STRESS-095 are flagged as stacked but read acceptably.
- **Recommendations:**
  - Run `_repair_shape` and the gloss-ceiling check on every gloss in `_verify`.
  - Widen `MALFORMED_MARKS` to `[,;:]\s*[.!?]` and `[.!?]\s*[,;:]`.

### B6. Verbatim source delivered: 1/100 passage, 2 paragraphs (STRESS-002 block 2); 7/100 in the B1 run (P1 when it occurs)
- **Root cause:**
  - In block 2, attempt 1 was invalid JSON (l.1873) and attempt 2 copied the source, so the only candidate was a copy.
  - The echo ranking added in `c8c4c3d` (l.404) only helps when some candidate is not a copy.
  - In the B1 run, STRESS-069 block 2 shows the second route: a false-positive `leak` (B8) demoted the only paraphrased attempt below the copy.
- **Related:** STAT's own copy warning fired in 9/100 passages. Each of these has at least one paragraph above the 0.55 lowering ceiling (`LOWERING_COPY_OVERLAP`, l.86), and 8 have one paragraph between 0.55 and 0.90.
- **Recommendation:** when every candidate for a block is a copy, run one sentence-by-sentence rewrite pass, reusing the `_repair_sentences` machinery. Failing that, mark the block "not adapted" and block it from being logged as a stimulus.

### B7. Paragraph structure lost: 45/100 (P2)
- **What happens:** the output has a different paragraph count from the source. Usually the model merges paragraphs; sometimes it splits them (STRESS-008: 4 → 5).
- **Root cause:**
  - `_restore_breaks` (l.798) restores breaks only when the reply has exactly one line per source paragraph.
  - `breaks` is second to last in `BlockRewrite.score` (l.418), so a merged rewrite beats a correctly broken one that fails any other check.
- **Effect:** none on the 400-word block rule, since blocks are split before generation, but the reading layout differs from the source.
- **Recommendation:** re-segment deterministically. Align output sentences to source paragraphs by content overlap and re-insert the breaks, instead of asking the model.

### B8. False-positive instruction leaks: 2/100 (STRESS-061, STRESS-069) (P2)
- **Flagged sentences:**
  - "Revitalisation efforts include recording elderly speakers who still know the words";
  - "Many people imagine that translation simply means replacing each word with an equivalent word…".
- **Root cause:** the span heuristic `META_VERB` × `META_NOUN` (l.71–78) fires on ordinary content about language (*words*, *explain*, *replacing*, *keep*).
- **Effect:** `leak` is the top-ranked failure (l.402), so a false flag sends a real rewrite to the bottom of the ranking. That can deliver a copy, as in STRESS-069 in the B1 run.
- **Recommendation:** apply the span heuristic only to the comma phrase right after a protected keyword (a gloss position), and exempt nouns that occur in the source paragraph.

### B9. Alert noise and contradictions (P2)
- **Volume:** 4.18 warnings per passage on average.
  - "Non-target words above A2+ remain": 100/100.
  - "negations differ": 71/100, most of them paraphrases.
- **Contradictions:**
  - 15/100 passages show both "Sentences are longer than the target allows" and "The text is simpler than requested", for different blocks, with no block named in the summary banner.
  - "Protected keywords missing" fires in the 5 first-occurrence cases, where the keyword appears elsewhere in the text, which can look like a false alert to a researcher. It is correct per block, but the wording should say "lost at its first occurrence (block n)".
- **Recommendation:** group warnings by block and severity, and keep the per-word lists out of the banner.

### B10. Word-count drift beyond ±12%: 15/100 (P3)
- **Range:** −22% to +53% (STRESS-018 grew to 616 words).
- **Root cause:** `parity` ranks near the bottom of `score`, and the budget is spent on `lexis`.

### B11. Duplicated sentence: 1/100 (STRESS-072) (P3)
- **Example:** "Health organisations recommend around one hundred and fifty minutes of moderate activity per week." appears twice; the model restated it in the last paragraph.
- **Root cause:** no check looks for duplicate sentences across a block.
- **Recommendation:** reject exact duplicate sentences in `_verify`.

### Audit artefacts and non-bugs (verified by hand)
| Flag | n/100 | Verdict |
|---|---|---|
| `repeated_clause` | 11 | **False positives** of `_echoes` (l.1939) on normal A2 cohesion, e.g. "These breaks happen along fault lines ‖ Fault lines are cracks…". STAT uses `_echoes` only to accept repairs, and it rejected none in this run, but it could reject valid simplified repairs. P3. |
| `keyword_moved_paragraph` | 5 | Lemma artefacts: the source had *bacterial*, the output *bacteria*. Not misrouting. |
| `repair_wrong_block`, `paragraph_lost_sentences`, `no_final_punct`, `malformed_marks` (STAT regex) | 0 | No cross-block misrouting, no dropped sentences per paragraph, no unterminated paragraphs. |
| `leak_scan` (independent regex) | 1 | False positive ("Work **here is** often short…"). No real prompt leakage was found in any of the 100 final texts. |
| Pipeline errors, timeouts, crashes | 0 | 4 invalid JSON replies, all recovered within the attempt loop (see B2/B6). |

---

## 6. Prioritised fix list (not applied: no code changes were made)

| # | Fix | Addresses | Location |
|---|---|---|---|
| 1 | Add a band-attainment check ranked above `lexis`; lower the A2+ length ceiling to about 11; give extra attempts to blocks still above the target | B1 (59/100) | `_verify` l.1743, l.132, l.84 |
| 2 | Require a gloss when one was requested, or derive `recovered` from detected glosses only | B3 (data integrity) | `_check_repair` l.2152, `_rewrite` l.1885, `adapt` l.1421 |
| 3 | Window repairs: accept a sentence count within ±1 when all keywords are restored; require all keywords before accepting | B2 | `_check_repair` l.2148, l.2159 |
| 4 | Remove the WordNet definition from the recovery feedback; guard sense glosses on multi-word keywords | B4 | `_restore_feedback` l.1815 |
| 5 | Run gloss shape and ceiling checks in `_verify`; widen `MALFORMED_MARKS` | B5 | l.1653–1675, l.185 |
| 6 | All-copies fallback: one sentence-wise rewrite pass, or a "not adapted" block; do not count invalid JSON as an attempt | B6, B2 | `_rewrite` l.1856–1931 |
| 7 | Restrict the leak span heuristic to gloss positions | B8 | `instruction_leak` l.597 |
| 8 | Deterministic paragraph re-segmentation | B7 | `_restore_breaks` l.798 |
| 9 | Group and label warnings per block; rename the first-occurrence loss alert | B9 | `adapt` warnings l.1415–1520 |
| 10 | Reject duplicate sentences; recheck word-count parity ranking | B10, B11 | `_verify` |

A regression test should come with each fix, as was done for `c8c4c3d`. Then the stress test can be rerun with `scripts/run_stress.py --target-level A2 --out-dir …` and the audit script on the same corpus, for a paired before/after comparison.

---

## Appendix A. Mis-configured first run (effective target B1), `../stress_v13_100_targetB1/`

This run used the same corpus and commit, with A2+ passed as the *selected* level, which gave an effective target of B1.

- **Levels:** source → adapted gave 67 at B1, 30 at B1+, 2 at B2 and 1 at A2+. So 68/100 reached the B1 target.
- **Keywords:** 99.0% retained (4 missing).
- **Copies:** 7/100 passages contained verbatim paragraphs, and 2 whole blocks were echoed (STRESS-003, -046).
- **Same defects:** the false gloss flag (STRESS-076) and the false leaks (STRESS-061, -095) recur.

The softer target produced fewer keyword losses (fewer rewrites deep enough to paraphrase keywords away) but more verbatim copies. This is consistent with B6: copies arise when the model makes little change and no paraphrased candidate exists.

## Appendix B. Files

| File | Content |
|---|---|
| `results.jsonl` | One JSON record per passage, flushed on completion: source, adapted text, keywords and metadata, full attempt log with `sentence_repairs`, before/after profiles, warnings, latency |
| `stress_full_audit.json` | Running audit with settings and commit; `failures` is empty |
| `stress_v13_100_metrics.csv` | 100 rows × 46 columns of pre/post metrics, overlaps, keyword outcome counts, repairs, flags |
| `audit_findings.json` | Per passage: every flag with its evidence, per-keyword outcomes, warnings |
| `report_tables.md` | Machine-generated tables (§3–§5) |
| `run.log` | Runner console log |
