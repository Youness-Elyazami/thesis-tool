# Stress run tables (n = 100 passages, 0 failures)

## Pre vs. post descriptive statistics

| Measure | Source mean (SD) | Source median [IQR] | Source min–max | Adapted mean (SD) | Adapted median [IQR] | Adapted min–max | Paired Δ mean (SD) | Paired Δ median |
|---|---|---|---|---|---|---|---|---|
| Composite CEFR score | 3.81 (0.13) | 3.81 [0.20] | 3.54–4.17 | 2.78 (0.26) | 2.79 [0.39] | 2.18–3.56 | -1.03 (0.27) | -1.01 |
| CEFR distance from A2+ (steps) | 2.64 (0.48) | 3.00 [1.00] | 2–3 | 0.59 (0.60) | 1.00 [1.00] | -1–2 | -2.05 (0.76) | -2.00 |
| B2–C2 content lemmas (n) | 22.11 (5.79) | 21.50 [6.00] | 10–43 | 9.37 (5.24) | 9.00 [6.75] | 2–34 | -12.74 (5.68) | -13.00 |
| B2–C2 content lemmas (%) | 13.79 (3.37) | 13.62 [3.83] | 6.06–23.63 | 6.39 (3.07) | 5.94 [4.31] | 1.44–18.18 | -7.40 (3.27) | -7.49 |
| Mean Zipf frequency | 4.81 (0.08) | 4.82 [0.10] | 4.57–4.97 | 5.06 (0.09) | 5.06 [0.14] | 4.83–5.25 | 0.25 (0.08) | 0.25 |
| Words per sentence | 19.57 (1.34) | 19.56 [1.82] | 15.41–23.00 | 11.09 (2.25) | 10.68 [2.13] | 6.44–20.70 | -8.48 (2.67) | -8.64 |
| Subordinate clauses per sentence | 1.20 (0.27) | 1.15 [0.36] | 0.76–2.19 | 0.61 (0.24) | 0.57 [0.34] | 0.17–1.48 | -0.59 (0.28) | -0.60 |
| Word count | 416.97 (10.03) | 416.50 [13.75] | 402–455 | 406.61 (41.15) | 405.50 [38.50] | 320–616 | -10.36 (40.05) | -12.00 |

## CEFR band transition matrix (rows: source, columns: adapted)

| Source \ Adapted | A2 | A2+ | B1 | B1+ | Total |
|---|---|---|---|---|---|
| B1+ | 2 | 13 | 20 | 1 | 36 |
| B2 | 1 | 25 | 36 | 2 | 64 |
| Total | 3 | 38 | 56 | 3 | 100 |

## Keyword retention and gloss outcomes

| Group | Keywords | comma_gloss | plain_restore | untouched | gloss_flag_without_gloss | missing | Retention % |
|---|---|---|---|---|---|---|---|
| All keywords | 400 | 20 (5.0%) | 6 (1.5%) | 353 (88.2%) | 1 (0.2%) | 20 (5.0%) | 95.0 |
| Single-word | 193 | 8 (4.1%) | 4 (2.1%) | 171 (88.6%) | 1 (0.5%) | 9 (4.7%) | 95.3 |
| Multi-word | 207 | 12 (5.8%) | 2 (1.0%) | 182 (87.9%) | 0 (0.0%) | 11 (5.3%) | 94.7 |
| CEFR A1 | 25 | 0 (0.0%) | 0 (0.0%) | 25 (100.0%) | 0 (0.0%) | 0 (0.0%) | 100.0 |
| CEFR A2 | 53 | 0 (0.0%) | 0 (0.0%) | 50 (94.3%) | 0 (0.0%) | 3 (5.7%) | 94.3 |
| CEFR B1 | 133 | 6 (4.5%) | 3 (2.3%) | 117 (88.0%) | 0 (0.0%) | 7 (5.3%) | 94.7 |
| CEFR B2 | 83 | 10 (12.0%) | 1 (1.2%) | 66 (79.5%) | 1 (1.2%) | 5 (6.0%) | 94.0 |
| CEFR C1 | 21 | 0 (0.0%) | 1 (4.8%) | 18 (85.7%) | 0 (0.0%) | 2 (9.5%) | 90.5 |
| CEFR C2 | 71 | 4 (5.6%) | 1 (1.4%) | 64 (90.1%) | 0 (0.0%) | 2 (2.8%) | 97.2 |
| CEFR unknown | 14 | 0 (0.0%) | 0 (0.0%) | 13 (92.9%) | 0 (0.0%) | 1 (7.1%) | 92.9 |

## Anomaly flag counts (passages flagged / n)

| Flag | Passages | Examples |
|---|---|---|
| cefr_above_target | 59/100 | STRESS-002, STRESS-003, STRESS-004, STRESS-006 |
| paragraphs_changed | 45/100 | STRESS-003, STRESS-004, STRESS-005, STRESS-006 |
| long_sentences | 23/100 | STRESS-002, STRESS-010, STRESS-011, STRESS-012 |
| keyword_lost_in_paragraph | 17/100 | STRESS-001, STRESS-011, STRESS-035, STRESS-043 |
| word_count_drift | 15/100 | STRESS-006, STRESS-007, STRESS-018, STRESS-022 |
| repeated_clause | 11/100 | STRESS-008, STRESS-014, STRESS-015, STRESS-024 |
| near_copy_paragraph | 8/100 | STRESS-003, STRESS-009, STRESS-013, STRESS-028 |
| keyword_moved_paragraph | 5/100 | STRESS-013, STRESS-025, STRESS-045, STRESS-061 |
| alert_missing_but_present | 5/100 | STRESS-020, STRESS-037, STRESS-043, STRESS-075 |
| gloss_stacked | 3/100 | STRESS-006, STRESS-030, STRESS-095 |
| gloss_hard_words | 2/100 | STRESS-047, STRESS-076 |
| leak_stat | 2/100 | STRESS-061, STRESS-069 |
| verbatim_paragraph | 1/100 | STRESS-002 |
| block_echo | 1/100 | STRESS-002 |
| alert_dropped_but_not_glossed | 1/100 | STRESS-025 |
| glossed_flag_without_gloss | 1/100 | STRESS-025 |
| gloss_clause | 1/100 | STRESS-040 |
| leak_scan | 1/100 | STRESS-056 |
| duplicate_sentence | 1/100 | STRESS-072 |

## Runtime

Seconds per passage: mean 24.2 (SD 2.9), median 23.9, IQR 2.9, range 19.7–37.5; total 0.67 h.
