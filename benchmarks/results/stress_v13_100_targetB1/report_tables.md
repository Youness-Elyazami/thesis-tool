# Stress run tables (n = 100 passages, 0 failures)

## Pre vs. post descriptive statistics

| Measure | Source mean (SD) | Source median [IQR] | Source min–max | Adapted mean (SD) | Adapted median [IQR] | Adapted min–max | Paired Δ mean (SD) | Paired Δ median |
|---|---|---|---|---|---|---|---|---|
| Composite CEFR score | 3.81 (0.13) | 3.81 [0.20] | 3.54–4.17 | 3.21 (0.23) | 3.20 [0.27] | 2.74–4.05 | -0.61 (0.23) | -0.60 |
| CEFR distance from A2+ (steps) | 2.64 (0.48) | 3.00 [1.00] | 2–3 | 1.33 (0.53) | 1.00 [1.00] | 0–3 | -1.31 (0.65) | -1.00 |
| B2–C2 content lemmas (n) | 22.11 (5.79) | 21.50 [6.00] | 10–43 | 12.54 (5.83) | 12.00 [7.00] | 3–34 | -9.57 (6.20) | -10.00 |
| B2–C2 content lemmas (%) | 13.79 (3.37) | 13.62 [3.83] | 6.06–23.63 | 7.62 (3.11) | 7.64 [4.36] | 1.85–19.21 | -6.16 (3.30) | -6.12 |
| Mean Zipf frequency | 4.81 (0.08) | 4.82 [0.10] | 4.57–4.97 | 4.97 (0.09) | 4.98 [0.11] | 4.75–5.14 | 0.16 (0.07) | 0.15 |
| Words per sentence | 19.57 (1.34) | 19.56 [1.82] | 15.41–23.00 | 14.58 (2.65) | 14.66 [4.05] | 10.29–21.45 | -4.99 (2.79) | -5.29 |
| Subordinate clauses per sentence | 1.20 (0.27) | 1.15 [0.36] | 0.76–2.19 | 0.85 (0.30) | 0.79 [0.40] | 0.37–1.80 | -0.35 (0.23) | -0.36 |
| Word count | 416.97 (10.03) | 416.50 [13.75] | 402–455 | 435.28 (43.42) | 426.00 [48.75] | 370–635 | 18.31 (41.81) | 6.50 |

## CEFR band transition matrix (rows: source, columns: adapted)

| Source \ Adapted | A2+ | B1 | B1+ | B2 | Total |
|---|---|---|---|---|---|
| B1+ | 1 | 27 | 8 | 0 | 36 |
| B2 | 0 | 40 | 22 | 2 | 64 |
| Total | 1 | 67 | 30 | 2 | 100 |

## Keyword retention and gloss outcomes

| Group | Keywords | comma_gloss | plain_restore | untouched | gloss_flag_without_gloss | missing | Retention % |
|---|---|---|---|---|---|---|---|
| All keywords | 400 | 6 (1.5%) | 0 (0.0%) | 389 (97.2%) | 1 (0.2%) | 4 (1.0%) | 99.0 |
| Single-word | 193 | 3 (1.6%) | 0 (0.0%) | 187 (96.9%) | 1 (0.5%) | 2 (1.0%) | 99.0 |
| Multi-word | 207 | 3 (1.4%) | 0 (0.0%) | 202 (97.6%) | 0 (0.0%) | 2 (1.0%) | 99.0 |
| CEFR A1 | 25 | 0 (0.0%) | 0 (0.0%) | 25 (100.0%) | 0 (0.0%) | 0 (0.0%) | 100.0 |
| CEFR A2 | 53 | 0 (0.0%) | 0 (0.0%) | 52 (98.1%) | 0 (0.0%) | 1 (1.9%) | 98.1 |
| CEFR B1 | 133 | 0 (0.0%) | 0 (0.0%) | 132 (99.2%) | 0 (0.0%) | 1 (0.8%) | 99.2 |
| CEFR B2 | 83 | 2 (2.4%) | 0 (0.0%) | 78 (94.0%) | 1 (1.2%) | 2 (2.4%) | 97.6 |
| CEFR C1 | 21 | 1 (4.8%) | 0 (0.0%) | 20 (95.2%) | 0 (0.0%) | 0 (0.0%) | 100.0 |
| CEFR C2 | 71 | 3 (4.2%) | 0 (0.0%) | 68 (95.8%) | 0 (0.0%) | 0 (0.0%) | 100.0 |
| CEFR unknown | 14 | 0 (0.0%) | 0 (0.0%) | 14 (100.0%) | 0 (0.0%) | 0 (0.0%) | 100.0 |

## Anomaly flag counts (passages flagged / n)

| Flag | Passages | Examples |
|---|---|---|
| near_copy_paragraph | 42/100 | STRESS-002, STRESS-005, STRESS-008, STRESS-010 |
| paragraphs_changed | 34/100 | STRESS-003, STRESS-004, STRESS-006, STRESS-007 |
| cefr_above_target | 32/100 | STRESS-002, STRESS-007, STRESS-010, STRESS-011 |
| word_count_drift | 19/100 | STRESS-007, STRESS-010, STRESS-022, STRESS-023 |
| keyword_lost_in_paragraph | 9/100 | STRESS-001, STRESS-024, STRESS-042, STRESS-054 |
| verbatim_paragraph | 7/100 | STRESS-003, STRESS-018, STRESS-022, STRESS-046 |
| near_copy_passage | 6/100 | STRESS-002, STRESS-013, STRESS-022, STRESS-046 |
| repeated_clause | 6/100 | STRESS-008, STRESS-052, STRESS-077, STRESS-078 |
| keyword_moved_paragraph | 5/100 | STRESS-013, STRESS-034, STRESS-035, STRESS-067 |
| block_echo | 2/100 | STRESS-003, STRESS-046 |
| alert_missing_but_present | 2/100 | STRESS-057, STRESS-094 |
| leak_stat | 2/100 | STRESS-061, STRESS-095 |
| alert_dropped_but_not_glossed | 1/100 | STRESS-076 |
| glossed_flag_without_gloss | 1/100 | STRESS-076 |

## Runtime

Seconds per passage: mean 25.0 (SD 6.4), median 24.0, IQR 3.1, range 20.6–83.9; total 0.69 h.
