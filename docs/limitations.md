# Methodological, Technical, and Operational Limitations of STAT

This chapter sets out the limits within which STAT (Smart Text Adaptation Tool) and the stimuli it produces should be interpreted. Every figure below is taken from two sources in this repository: the design record in [`methodology_rationale.md`](methodology_rationale.md) and the 100-passage stress test in [`benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md`](../benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md). The stress test was run on pipeline commit `c8c4c3d` with `src/` unchanged throughout. Three integrity fixes were made afterwards (gloss logging, gloss checks on full rewrites, and paragraph breaks). They did not change the CEFR gates or the sentence-length limits, so the attainment and retention figures reported here remain the baseline for the frozen system.

## 1. Researcher Positionality and Scope: Applied Linguistics, not Computer Science

STAT was designed and built by a Master's student in Applied Linguistics, not by a computer scientist or a machine-learning engineer. This fact shapes both what the tool is and what it should be judged against.

STAT is a domain-grounded research instrument. It was built to solve one pedagogical problem: producing adaptive *i+1* reading input (Krashen, 1985) for the study of incidental L2 vocabulary acquisition among Moroccan 2ème année Baccalaureate EFL learners. It makes no contribution to core NLP architecture. No model was trained or fine-tuned for this project. STAT combines established, openly available components (`spaCy` for parsing, `cefrpy` and `wordfreq` for lexical profiling, Princeton WordNet for sense information, and a locally hosted `qwen3.5` model served through Ollama for generation) and wraps them in pedagogical constraints that come from second language acquisition research: protected target keywords, necessity-gated glossing, a ±12% word-count parity rule, and a three-group quasi-experimental condition structure.

The engineering priorities follow from this purpose and from the setting in which the study takes place.

- **Offline accessibility.** Moroccan public secondary schools cannot be assumed to have reliable internet access or budgets for commercial API services. STAT therefore runs entirely on one research computer within a 16 GB RAM envelope, and participant texts stay on that machine in the default configuration.
- **Transparent linguistic diagnostics.** A researcher in applied linguistics must be able to explain, in the thesis and at the defence, why a text was classed at a given level. STAT therefore separates deterministic profiling from generation: the model rewrites, but a rule-based profiler measures both the source and the output, and every component of the score is displayed.
- **Reproducible experimental logging.** Each adaptation and each reading is stored in an append-only SQLite log with UTF-8 CSV export for analysis in GNU PSPP, together with the model name, settings and verification outcomes.

These priorities were chosen over production-scale software engineering. STAT has no user authentication, no horizontal scaling, no formal security audit, and no guarantee of identical output across hardware or Ollama versions. Its classroom network mode is unencrypted and suitable only on a trusted network under supervision. These are deliberate limits of scope rather than oversights, but they mean that STAT should be read as a research instrument for one study, not as deployable educational software.

## 2. Local Small Language Model (9B) Constraints and the Necessity of Human-in-the-Loop Verification

The stress test adapted `n = 100` original B2-range expository passages (64 measured at B2 and 36 at B1+ by STAT's profiler) under the `Experimental i+1` condition with `qwen3.5:9b`, aiming at an effective target of `A2+`. All 100 passages completed with no crashes or timeouts, at a mean of 24.2 seconds per passage.

Simplification was large and consistent:

- the mean CEFR composite fell from **3.81** to **2.78** (paired Δ −1.03, *d<sub>z</sub>* = −3.8);
- mean sentence length fell from **19.6** to **11.1** words;
- the share of distinct B2 to C2 content lemmas fell from 13.8% to 6.4%;
- **380 of 400** protected target keywords (**95%**) survived.

Target attainment, however, was limited. Only **41%** of passages reached `A2+` or lower autonomously (38 at `A2+` and 3 at `A2`). **56%** settled at `B1` and **3%** at `B1+`. Starting from a slightly easier source did not change this much: 15 of 36 B1+ sources reached the target, against 26 of 64 B2 sources. In other words, a 9-billion-parameter model running locally reliably moves a B2 text down by about one CEFR band, but it does not reliably reach the final half-step to `A2+` without help.

### 2.1 Why `adapter.py` was frozen rather than tightened further

The stress-test report identifies the mechanisms behind the shortfall and proposes stricter controls, such as a band-attainment check ranked above the lexical check, a lower `A2+` sentence-length ceiling of about 11 words, and extra attempts for blocks still above target. These were deliberately not applied, and the adaptation module was frozen. The decision is an engineering trade-off grounded in the telemetry:

- **The existing gates already exhaust the attempt budget.** The strict non-target lexical ceiling (zero above-target lemmas outside the keywords) failed in 200 of 200 final block attempts, so every block already used its full two attempts. A further rejection gate cannot make a 9B model produce a compliant rewrite; it can only add attempts, and each attempt adds generation time on the offline machine.
- **Tighter limits oscillate.** Of 101 blocks whose sentences were too long on the first attempt, 41 came back too choppy on the second. The current 9.5 to 12 word window is already narrow, and lowering the ceiling would push more rewrites against the minimum.
- **Stronger simplification costs keywords.** The keyword losses concentrate where the model rewrites most aggressively. In the earlier 50-passage benchmark, 7 of the 10 passages that lost keywords were among those that reached `A2`/`A2+`. In the stress test, a misconfigured first run with a softer `B1` target retained 99.0% of keywords, against 95.0% at the `A2+` target. Forcing every text down to `A2+` would therefore be expected to lower keyword retention, which is the variable the study depends on most.

For a vocabulary-acquisition study, a stimulus that keeps its target items at a slightly higher level is more useful than one that reaches the band but loses the words being studied. The system was frozen at the point where retention was high and simplification strong, and the final half-step was assigned to the researcher.

### 2.2 Human-in-the-loop verification as design, not workaround

STAT's diagnostic alert banners and the Step 3 side-by-side comparison are therefore part of the intended workflow, not a patch over model weakness. Automated adaptation performs the costly work: lexical substitution, clause splitting and syntactic restructuring across a 400-word passage, which it does with very large effect sizes. The researcher then verifies stimulus validity before any classroom use. Step 3 places the source and the adapted text side by side with their composite scores, component measures, words above the target band, keyword survival and detected glosses, and the warning banner names residual problems such as remaining above-target words, sentences above the length limit, or a lost keyword. The researcher reads each text, corrects or rejects it, and approves only stimuli that meet the protocol in Section 5.

This division of labour is candid about what a local small model can do, and it keeps the final judgement of stimulus validity with the person accountable for the study. Its cost is that the quality of the delivered stimuli depends partly on the researcher's care, and that the autonomous figures above should not be presented as the quality of the classroom materials.

## 3. Heuristic Calibration of the Continuous CEFR Composite Index

STAT reports text difficulty as a continuous composite score from 1.0 (`A1`) to 6.0 (`C2`) and maps it onto 11 levels at intervals of 0.5. The composite combines a lexical score with weight `0.6` (mean `cefrpy` level and mean `wordfreq` Zipf frequency) and a syntactic score with weight `0.4` (sentence length, clause density, parse-tree depth, complex nominals and passives). Because the weighted score was observed to underrate texts above `A1`, an upward shift of up to `+0.5` is phased in linearly between weighted scores of `1.25` and `2.25`. The CEFR's own plus levels (`A2+`, `B1+`, `B2+`) are extended symmetrically with `A1+` and `C1+`, which are STAT's additions and not CEFR categories.

As documented in [`methodology_rationale.md`](methodology_rationale.md), these weights, scaling anchors and the calibration shift are a theoretically motivated heuristic operationalisation. They follow the lexical-syntactic logic of L2 readability research (Crossley, Greenfield & McNamara, 2008; François & Fairon, 2012; Xia, Kochmar & Briscoe, 2016), but they were chosen by design judgement and adjusted against a small set of author-written samples. They are not regression or classifier weights estimated from Moroccan EFL learners' difficulty ratings or reading-comprehension scores on graded texts. The composite therefore cannot claim to reproduce how this learner population experiences text difficulty, and its levels are estimates rather than measurements.

A second limitation concerns the scale itself. STAT places its 11 levels at equal intervals so that a single half-step can serve as the unit of *i+1* targeting at every level. The CEFR does not claim that its levels or plus levels are equidistant, and nothing guarantees equal psycholinguistic spacing between adjacent bands: the distance from `A2+` to `B1` may not equal the distance from `B1` to `B1+` for a real reader. A text scored at 2.78 sits just inside `B1` by a fixed cut-off at 2.75, but it may be no harder in practice than one scored 2.70 at `A2+`. This is why automated band labels are always paired with manual inspection in Step 3, and why the composite should be validated against independently graded texts or learner data before its levels are reported as measured outcomes.

## 4. Lexical Resource, Word-Sense Disambiguation, and Learner-Population Blind Spots

STAT relies on general English lexical resources: `cefrpy` for word-level CEFR labels, `wordfreq` for corpus frequency (Zipf scores), and Princeton WordNet (Miller, 1995) with a Lesk-based word-sense disambiguation procedure (Lesk, 1986) for sense resolution and gloss suggestions. None of these resources was built for Moroccan learners or for pedagogical glossing, and three consequences were observed or follow directly from their design.

**(a) WordNet definitions are not learner definitions.** WordNet glosses are written for lexicographic completeness, so they can be overly encyclopaedic, culturally specific, or attached to the wrong sense of a polysemous item. Some senses are US-centric: WordNet's first sense of *public school* describes a tuition-free state school, which is the American meaning, whereas the British meaning is a fee-paying private school. Lesk selects the sense whose definition shares the most words with the sentence, and it has no accuracy estimate for these texts. In the stress test, one keyword was glossed with the wrong sense (*campaigners* glossed as "a politician who is running for public office" in a passage about suffrage campaigners), and one multi-word keyword received the sense of its head noun only (*sustainable tourism* glossed as "the business of providing services to tourists"). For this reason Step 2 shows each resolved sense in an editable field, and a researcher-corrected meaning replaces the automatic sense before any generation request.

**(b) Automated comma glosses can echo the dictionary or exceed the lexical ceiling.** When a gloss is requested, the model may copy the WordNet definition instead of writing a learner-friendly paraphrase, or use words that are themselves above the target. In the stress test, 4 of the 20 delivered comma glosses were clearly defective. One copied the dictionary ("eyewitness testimony, a solemn statement made under oath", where *solemn* is rated C1 and *oath* B2), and the others contained a finite clause, a garbled chain of comma phrases, or malformed punctuation (", ."). The three glosses derived from WordNet senses (*campaigners*, *eyewitness testimony*, *sustainable tourism*) all raised STAT's own dictionary-copy warning and were still delivered by the autonomous pipeline. The post-test integrity fixes now apply shape, ceiling and dictionary-copy checks to every gloss, but those checks detect and flag problems rather than guaranteeing a good gloss, so every gloss must still be read and, if necessary, rewritten during Step 3 review.

**(c) General English frequency norms do not model cross-linguistic facilitation.** `wordfreq` and `cefrpy` describe English as used by English speakers and as taught in general CEFR-based courses. They do not model what this learner population already brings to a text. Moroccan Baccalaureate students typically study French and Arabic before or alongside English, so many French-English cognates (for example *pollution*, *organisation*, *industry* or *vulnerable*) may be transparent to them regardless of the band a general word list assigns. STAT may therefore overestimate the difficulty of cognate-rich texts, protect or gloss items that learners already recognise, and replace transparent cognates with less familiar Germanic equivalents during simplification. This is a structural blind spot rather than a measured effect: STAT contains no cognate list, and no data from the target population were used to adjust its lexical estimates. A cognate-aware adjustment, or a check of the target items against the learners' French vocabulary, would be a natural extension.

## 5. Operational Boundaries and Stimulus Standardisation Protocol

### 5.1 The `Experimental i+1` target-level offset

In the `experimental_i_plus_1` condition, the server automatically raises the selected target by one half-step (`+0.5`) to implement *i+1*. The researcher therefore selects the **base** level, not the final one. To produce `A2+` stimuli, the researcher selects `A2`, and the automatic shift aims the rewrite directly at `A2+`. Selecting `A2+` instead would aim the rewrite at `B1`.

This is not a hypothetical risk. The first full stress-test run passed `A2+` as the selected level, which produced an effective target of `B1`. That run was kept separately and is not part of the reported `A2+` results (68 of 100 passages reached its `B1` target, with 99.0% keyword retention). Because the condition fixes the shift on the server and the effective settings are logged, such an error is detectable in the data, but it cannot be prevented by the software. Consistent level selection across conditions is a procedural responsibility, and the study protocol should state the base level to select for each group.

### 5.2 Benchmark outputs versus classroom stimuli

Two kinds of output must be kept apart in the thesis.

- **Raw autonomous benchmark outputs** are the texts STAT produces with no human intervention, with every drawer option left on "auto". These are what [`STRESS_TEST_REPORT.md`](../benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md) reports. They measure system capability, including its failures, and should be cited as evidence of what the tool does on its own.
- **Researcher-verified classroom stimuli** are the texts actually given to participants. Each one is generated by STAT, inspected in Step 3, and accepted only when it meets the stimulus criteria (target band reached or justified, every target keyword present at its first occurrence, glosses checked, word count within ±12%, no verbatim source paragraphs).

The logging pipeline treats these two stages differently, and this must be reported precisely. The CSV export and the append-only database record the text as STAT generated it, in `adapted_text`, together with its measured scores, model, settings and verification outcomes. Step 3 allows a copy of the adapted passage to be polished, with word counts recalculated, but these edits are neither logged nor re-verified, and the reading view is disabled until the logged text is restored, so that participants in the reading view always see the stored `adapted_text`. A manually polished text is therefore an unrecorded stimulus unless it is documented separately.

To keep strict experimental equivalence across treatment groups, the following protocol applies:

1. Generate each stimulus in the correct condition and base level, so that its condition, target, model and settings are logged.
2. Review it in Step 3. Where it falls short, prefer regenerating it, or correcting the sense in Step 2 and regenerating, over editing by hand, because a regenerated text is fully logged and re-measured.
3. Where a manual edit is unavoidable, archive the final text with a reference to the original row's `ref_event_id`, re-profile it with STAT, and report the number and nature of edits per condition in the thesis.
4. Apply the same acceptance criteria and the same level of editing to both experimental groups, so that any difference between them reflects the *i+1* offset and not unequal researcher intervention.
5. Generate all experimental stimuli with a single model, and do not pool stimuli generated before and after the post-stress-test integrity fixes without checking them.

These boundaries do not undermine the use of STAT in the study, but they define its role precisely: STAT is a transparent, logged and reproducible first-pass adaptation instrument, and the validity of the final stimuli rests on the documented human verification that follows it.

## References

- Council of Europe. (2020). *Common European Framework of Reference for Languages: Learning, teaching, assessment. Companion volume*. Council of Europe Publishing.
- Crossley, S. A., Greenfield, J., & McNamara, D. S. (2008). Assessing text readability using cognitively based indices. *TESOL Quarterly*, 42(3), 475-493.
- François, T., & Fairon, C. (2012). An "AI readability" formula for French as a foreign language. *Proceedings of the 2012 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL)*, 466-477.
- Krashen, S. D. (1985). *The Input Hypothesis: Issues and Implications*. Longman.
- Lesk, M. (1986). Automatic sense disambiguation using machine readable dictionaries. *Proceedings of SIGDOC '86*, 24-26.
- Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM*, 38(11), 39-41.
- Xia, M., Kochmar, E., & Briscoe, T. (2016). Text readability assessment for second language learners. *Proceedings of the 11th Workshop on Innovative Use of NLP for Building Educational Applications (BEA)*, 12-22.
