# Methodology & System Design Rationale

## 1. Hybrid Offline NLP-SLM Architecture
- **Deterministic Profiling + Generative Adaptation:** Lexical profiling (`spaCy`, `cefrpy`, `wordfreq`) and syntactic parsing are decoupled from local Small Language Model (`Ollama` / `qwen3.5:4b`) generation. This ensures reproducible text diagnostics, offline classroom deployment within a 16 GB RAM envelope, and strict experimental control.

## 2. Proficiency Bands vs. Academic & Technical Register
- **Theoretical Distinction:** CEFR levels (`A1`-`C2`) index communicative proficiency rather than domain register. Following Nation (2001, 2013), general high-frequency words, academic vocabulary (Coxhead, 2000; Gardner & Davies, 2013), and discipline-specific technical terms represent distinct lexical dimensions.
- **Empirical Alignment:** Corpus mapping of the Academic Word List against the English Vocabulary Profile (Capel, 2010, 2012) demonstrates that academic lexis spans `B1` through `C2` (concentrated in `B2`-`C1`) rather than sitting exclusively at `C2`. Meanwhile, Hyland & Tse (2007) show that vocabulary behaves differently across disciplines in frequency and collocation. Consequently, the tool assesses CEFR proficiency separately from subject-matter jargon identification.

## 3. Granular 11-Level Scale & Composite Readability
- **Half-Step Calibration (`A1` to `C2` with `+` intervals):** Whole-band jumps often exceed a learner Zone of Proximal Development. Using 11 intervals allows fine-grained `i+1` targeting relative to either the source text level or a learner baseline (Krashen, 1985).
- **Weighted Lexical-Syntactic Index:** Text difficulty combines lexical level (`0.6` weight via `cefrpy` + `wordfreq` Zipf scores) and syntactic complexity (`0.4` weight via `spaCy` sentence length, subordinate/relative clause density, parse tree depth, and passive/complex nominals).
- **Implementation and Measurement Limits:** The profiler assigns each text a lexical and a syntactic score on a 1.0-6.0 scale, counting a subordinator and the clause it introduces as a single clause so that clause density is not inflated. To raise estimates observed to fall below the intended band, the weighted composite receives an upward adjustment of up to 0.5 points, phased in between 1.25 and 2.25. This adjustment and the scoring anchors are heuristics fitted to a small set of author-written samples, and therefore require validation against an independently graded CEFR corpus before the levels are treated as measurements. All 11 levels are accepted for post-adaptation coverage checks, but because vocabulary is rated in whole bands, a half-level (e.g., `B1+`) yields the same lexical coverage and target set as the band below it (`B1`).

## 4. Pedagogical Controls & Experimental Validity
- **Three-Group Quasi-Experimental Design:** Evaluates vocabulary acquisition across (1) `control` (unadapted input), (2) `untargeted_adaptation` (proficiency-matched rewrite without lexical targeting), and (3) `i_plus_1_targeted` (proficiency-matched rewrite embedding `i+1` target items).
- **Protected Target Keywords & Level-Gated Glossing:** Researcher-selected target lemmas remain intact across adaptation. Inline appositive/synonym scaffolding (1-2 occurrences) is triggered only when a target lemma exceeds the adapted text CEFR level; if the target level already encompasses the word, no gloss is inserted.
- **Word-Count Parity (+/-12%):** Constraining adapted length within 12% of the source text controls for time-on-task and working-memory load so post-test gains reflect lexical targeting rather than passage length.

## 5. Data Logging & Statistical Analysis Pipeline
- **Instrumentation:** Participant reading duration (`ms`), target gloss interactions, and condition metadata are logged in SQLite (WAL mode) with UTF-8 CSV export for one-way ANOVA in GNU PSPP, alongside external text validation via TAALES and TAACO.

## Key References
- Capel, A. (2010). A1-B2 vocabulary: Insights and issues arising from the English Profile Wordlists project. *English Profile Journal*, 1, e3.
- Capel, A. (2012). Completing the English Vocabulary Profile: C1 and C2 vocabulary. *English Profile Journal*, 3, e1.
- Coxhead, A. (2000). A new academic word list. *TESOL Quarterly*, 34(2), 213-238.
- Gardner, D., & Davies, M. (2013). A new academic vocabulary list. *Applied Linguistics*, 35(3), 305-327.
- Hyland, K., & Tse, P. (2007). Is there an "academic vocabulary"? *TESOL Quarterly*, 41(2), 235-253.
- Krashen, S. D. (1985). *The Input Hypothesis: Issues and Implications*. Longman.
- Nation, I. S. P. (2001). *Learning Vocabulary in Another Language*. Cambridge University Press.
