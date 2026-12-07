# Methodological, Technical, and Operational Limitations of STAT

This chapter sets out the limits within which STAT (Smart Text Adaptation Tool) and the reading stimuli it produces should be interpreted. It is written from the standpoint of applied linguistics: STAT is evaluated here as a research instrument for studying L2 vocabulary acquisition through comprehensible input, not as a piece of commercial software.

Every figure below is taken from two sources in this repository: the design record in [`methodology_rationale.md`](methodology_rationale.md) and the 100-passage stress test in [`benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md`](../benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md). The stress test was run on pipeline commit `c8c4c3d` with `src/` unchanged throughout. Three integrity fixes were made afterwards (gloss logging, gloss checks on full rewrites, and paragraph breaks). They did not change the CEFR gates or the sentence-length limits, so the attainment and retention figures reported here remain the baseline for the frozen system.

The chapter has six sections. Section 1 situates the instrument in its research context. Sections 2 to 4 treat the limits of the generative model, the readability index and the lexical resources. Section 5 sets out what STAT can and cannot control in a quasi-experimental classroom study, and Section 6 gives the operational protocol that turns STAT's output into standardised experimental stimuli.

## 1. Researcher Positionality, Research Context and Scope

### 1.1 An Applied Linguistics instrument, not a Computer Science contribution

STAT was designed and developed by a Master's candidate in Applied Linguistics (Theory, Research, and Pedagogy) at the Faculty of Educational Sciences (FSE), Mohammed V University in Rabat, not by a computer scientist or an NLP engineer. This fact shapes both what the tool is and what it should be judged against.

Early in the project, the scope was deliberately narrowed. A broad computational-linguistics prototype was set aside in favour of a domain-specific pedagogical research instrument with one purpose: producing adaptive *i+1* reading input (Krashen, 1985) for the study of incidental L2 vocabulary acquisition. STAT therefore makes no contribution to core NLP architecture, and no model was trained or fine-tuned for this project. It combines established, openly available components (`spaCy` for parsing, `cefrpy` and `wordfreq` for lexical profiling, Princeton WordNet for sense information, `FastAPI` for the local web interface, and a locally hosted `qwen3.5` model served through Ollama for generation) and wraps them in pedagogical constraints drawn from second language acquisition research: protected target keywords, necessity-gated glossing, a ±12% word-count parity rule, and a three-group quasi-experimental condition structure.

The contribution of the project lies in that wrapping. Its originality is the operationalisation of *i+1* as a measurable half-step on a continuous difficulty scale, the protection of target vocabulary through adaptation, and the logging of every stimulus for statistical analysis. Its limitations are, correspondingly, the limits of a researcher assembling and constraining existing tools rather than building new ones.

### 1.2 Target learners and their sociolinguistic ecology

STAT was built for Moroccan 2ème année Baccalaureate EFL learners, that is, final-year students in public high schools. These learners are typically at an `A2` baseline in English and are moving towards `B1`, which is why the planned stimuli are aimed at `A2` (matched to the baseline) for one experimental group and at `A2+` (one half-step above it, the *i+1* level) for the other.

Their linguistic repertoire matters for every lexical estimate STAT makes. Moroccan Darija is their everyday first language, Modern Standard Arabic is a language of schooling, and French is a strong academic language that many of them have studied for years and use in scientific subjects. English is therefore a third or fourth language, learned by readers who already command a large Romance vocabulary. STAT's lexical resources model none of this repertoire (Section 4.3), and its difficulty estimates should be read with that gap in mind.

### 1.3 Offline accessibility on consumer hardware

STAT was intentionally engineered to run entirely offline on consumer hardware, within a 16 GB RAM envelope, with no paid API dependencies and no cloud transmission of texts. The default generator is `qwen3.5:4b`; `qwen3.5:9b` is offered as a higher-capacity option for machines with a GPU and is the model used in the stress test. Profiling (`spaCy`, `cefrpy`, `wordfreq`, WordNet) runs locally, and the web interface is served on the researcher's own computer.

This constraint follows from the setting. Moroccan public schools cannot be assumed to have reliable internet access, institutional budgets for commercial API services, or data-protection arrangements for sending minors' reading materials and logs to foreign cloud providers. An instrument that requires only a laptop is viable and reproducible for teachers and researchers in that context, and it keeps participant data on the research machine.

The constraint has a direct cost, and it should be stated candidly. A local 9-billion-parameter model trades away the higher autonomous compliance that frontier cloud models would be expected to show on the same multi-constraint task. Section 2 documents the consequence: strong simplification, but incomplete autonomous attainment of the target band. The human-in-the-loop verification in Step 3 is the price of offline accessibility, and the design accepts it deliberately.

Two qualifications apply to "offline". First, the default model and the language resources must be downloaded once, at installation, which requires an internet connection; models should therefore be installed before participant sessions begin. Second, texts stay on the research machine only provided that no browser extension transmits page content, since the interface runs in the system's default browser.

### 1.4 Priorities chosen over production engineering

Three further priorities follow from the research purpose:

- **Transparent linguistic diagnostics.** A researcher in applied linguistics must be able to explain, in the thesis and at the defence, why a text was classed at a given level. STAT therefore separates deterministic profiling from generation: the model rewrites, but a rule-based profiler measures both the source and the output, and every component of the score is displayed.
- **Reproducible experimental logging.** Each adaptation and each reading is stored in an append-only SQLite log with UTF-8 CSV export for analysis in GNU PSPP, together with the model name, settings and verification outcomes.
- **Fixed generation settings.** Temperature, random seed, context window and prompt rules are constant, so that differences between conditions cannot be traced to model configuration.

These priorities were chosen over production-scale software engineering. STAT has no user authentication, no horizontal scaling, no formal security audit, and no guarantee of identical output across hardware or Ollama versions; the stored adapted text, not a regeneration, is therefore the record of each stimulus. Its classroom network mode is unencrypted and suitable only on a trusted network under supervision. These are deliberate limits of scope rather than oversights, but they mean that STAT should be read as a research instrument for one study, not as deployable educational software.

## 2. Local Small Language Model (9B) Constraints and the Necessity of Human-in-the-Loop Verification

The stress test adapted `n = 100` original B2-range expository passages (64 measured at B2 and 36 at B1+ by STAT's profiler) under the `Experimental i+1` condition with `qwen3.5:9b`, aiming at an effective target of `A2+`. All 100 passages completed with no crashes or timeouts, at a mean of 24.2 seconds per passage.

Simplification was large and consistent:

- the mean CEFR composite fell from **3.81** to **2.78** (paired Δ −1.03, *d<sub>z</sub>* = −3.8);
- mean sentence length fell from **19.6** to **11.1** words;
- the share of distinct B2 to C2 content lemmas fell from 13.8% to 6.4%;
- **380 of 400** protected target keywords (**95%**) survived.

Target attainment, however, was limited. Only **41%** of passages reached `A2+` or lower autonomously (38 at `A2+` and 3 at `A2`). **56%** settled at `B1` and **3%** at `B1+`. Starting from a slightly easier source did not change this much: 15 of 36 B1+ sources reached the target, against 26 of 64 B2 sources. In other words, a 9-billion-parameter model running locally reliably moves a B2 text down by about one CEFR band, but it does not reliably reach the final half-step to `A2+` without help.

For the target learners this final half-step is not trivial. For a reader at an `A2` baseline, an `A2+` text is the intended *i+1*, whereas a `B1` text is a full band above baseline and may exceed what the learner can comprehend without support. An autonomous `B1` output is therefore not an acceptable stimulus for this population as it stands; it is a draft that requires further adaptation or rejection.

### 2.1 Why `adapter.py` was frozen rather than tightened further

The stress-test report identifies the mechanisms behind the shortfall and proposes stricter controls, such as a band-attainment check ranked above the lexical check, a lower `A2+` sentence-length ceiling of about 11 words, and extra attempts for blocks still above target. These were deliberately not applied, and the adaptation module was frozen. The decision is an engineering trade-off grounded in the telemetry:

- **The existing gates already exhaust the attempt budget.** The strict non-target lexical ceiling (zero above-target lemmas outside the keywords) failed in 200 of 200 final block attempts, so every block already used its full two attempts. A further rejection gate cannot make a 9B model produce a compliant rewrite; it can only add attempts, and each attempt adds generation time on the offline machine.
- **Tighter limits oscillate.** Of 101 blocks whose sentences were too long on the first attempt, 41 came back too choppy on the second. The current 9.5 to 12 word window is already narrow, and lowering the ceiling would push more rewrites against the minimum.
- **Stronger simplification costs keywords.** The keyword losses concentrate where the model rewrites most aggressively. In the earlier 50-passage benchmark, 7 of the 10 passages that lost keywords were among those that reached `A2`/`A2+`. In the stress test, a misconfigured first run with a softer `B1` target retained 99.0% of keywords, against 95.0% at the `A2+` target. Forcing every text down to `A2+` would therefore be expected to lower keyword retention, which is the variable the study depends on most.

For a vocabulary-acquisition study, a stimulus that keeps its target items at a slightly higher level is more useful than one that reaches the band but loses the words being studied, because a lost target word removes the very exposure whose effect the study measures. The system was frozen at the point where retention was high and simplification strong, and the final half-step was assigned to the researcher.

### 2.2 Human-in-the-loop verification as design, not workaround

STAT's diagnostic alert banners and the Step 3 side-by-side comparison are therefore part of the intended workflow, not a patch over model weakness. Automated adaptation performs the costly work: lexical substitution, clause splitting and syntactic restructuring across a 400-word passage, which it does with very large effect sizes. The researcher then verifies stimulus validity before any classroom use. Step 3 places the source and the adapted text side by side with their composite scores, component measures, words above the target band, keyword survival and detected glosses, and the warning banner names residual problems such as remaining above-target words, sentences above the length limit, or a lost keyword. The researcher reads each text, corrects or rejects it, and approves only stimuli that meet the protocol in Section 6.

This division of labour mirrors established practice in materials development, where graded readers and adapted texts are written or checked by teachers who know their learners. It is candid about what a local small model can do, and it keeps the final judgement of stimulus validity with the person accountable for the study. Its cost is that the quality of the delivered stimuli depends partly on the researcher's care, and that the autonomous figures above should not be presented as the quality of the classroom materials.

## 3. Heuristic Calibration of the Continuous CEFR Composite Index

STAT reports text difficulty as a continuous composite score from 1.0 (`A1`) to 6.0 (`C2`) and maps it onto 11 levels at intervals of 0.5. The composite combines a lexical score with weight `0.6` (mean `cefrpy` level and mean `wordfreq` Zipf frequency) and a syntactic score with weight `0.4` (sentence length, clause density, parse-tree depth, complex nominals and passives). Because the weighted score was observed to underrate texts above `A1`, an upward shift of up to `+0.5` is phased in linearly between weighted scores of `1.25` and `2.25`. The CEFR's own plus levels (`A2+`, `B1+`, `B2+`) (Council of Europe, 2001, 2020; North, 2000) are extended symmetrically with `A1+` and `C1+`, which are STAT's additions and not CEFR categories.

As documented in [`methodology_rationale.md`](methodology_rationale.md), these weights, scaling anchors and the calibration shift are a theoretically motivated heuristic operationalisation. They follow the lexical-syntactic logic of L2 readability research (Crossley, Greenfield & McNamara, 2008; François & Fairon, 2012; Xia, Kochmar & Briscoe, 2016), but they were chosen by design judgement and adjusted against a small set of author-written samples. They are not regression or classifier weights estimated from Moroccan EFL learners' difficulty ratings or reading-comprehension scores on graded texts. Neither the formula nor its half-band cut-offs (`A1+` through `C1+`) has yet been psychometrically validated against empirical comprehension data or eye-tracking norms from Moroccan Baccalaureate learners. The composite therefore cannot claim to reproduce how this learner population experiences text difficulty, and its levels are estimates rather than measurements.

A second limitation concerns the scale itself. STAT places its 11 levels at equal intervals so that a single half-step can serve as the unit of *i+1* targeting at every level. The CEFR does not claim that its levels or plus levels are equidistant, and nothing guarantees equal psycholinguistic spacing between adjacent bands: the distance from `A2+` to `B1` may not equal the distance from `B1` to `B1+` for a real reader. A text scored at 2.78 sits just inside `B1` by a fixed cut-off at 2.75, but it may be no harder in practice than one scored 2.70 at `A2+`. Because the planned stimuli are aimed at `A2` and `A2+`, the cut-offs at 2.25 (`A2`/`A2+`) and 2.75 (`A2+`/`B1`) are exactly where the arbitrariness of a fixed boundary matters most: the study's central manipulation is a difference of one such interval (Section 5.1).

The lexical dimension carries a further population-specific bias, discussed in Section 4.3: because it is built on general English norms, it may overestimate the difficulty of cognate-rich texts for French-proficient readers. For these reasons automated band labels are always paired with manual inspection in Step 3, and the composite should be validated against independently graded texts or learner data before its levels are reported as measured outcomes. In the thesis, STAT's levels are best reported as a manipulation check on the stimuli (the adapted texts are measurably simpler than the sources on every component) rather than as a claim that each text matches a learner's proficiency.

## 4. Lexical Resource, Word-Sense Disambiguation, and Learner-Population Blind Spots

STAT relies on general English lexical resources: `cefrpy` for word-level CEFR labels, `wordfreq` for corpus frequency (Zipf scores), and Princeton WordNet (Miller, 1995) with a Lesk-based word-sense disambiguation procedure (Lesk, 1986) for sense resolution and gloss suggestions. None of these resources was built for Moroccan learners or for pedagogical glossing, and three consequences were observed or follow directly from their design.

### 4.1 WordNet definitions are not learner definitions

WordNet glosses are written for lexicographic completeness, so they can be overly encyclopaedic, culturally specific, or attached to the wrong sense of a polysemous item. Some senses are US-centric: WordNet's first sense of *public school* describes a tuition-free state school, which is the American meaning, whereas the British meaning is a fee-paying private school. Lesk selects the sense whose definition shares the most words with the sentence, and it has no accuracy estimate for these texts. In the stress test, one keyword was glossed with the wrong sense (*campaigners* glossed as "a politician who is running for public office" in a passage about suffrage campaigners), and one multi-word keyword received the sense of its head noun only (*sustainable tourism* glossed as "the business of providing services to tourists"). For this reason Step 2 shows each resolved sense in an editable field, and a researcher-corrected meaning replaces the automatic sense before any generation request.

### 4.2 Automated comma glosses can echo the dictionary or exceed the lexical ceiling

When a gloss is requested, the model may copy the WordNet definition instead of writing a learner-friendly paraphrase, or use words that are themselves above the target. In the stress test, 4 of the 20 delivered comma glosses were clearly defective. One copied the dictionary ("eyewitness testimony, a solemn statement made under oath", where *solemn* is rated C1 and *oath* B2), and the others contained a finite clause, a garbled chain of comma phrases, or malformed punctuation (", ."). The three glosses derived from WordNet senses (*campaigners*, *eyewitness testimony*, *sustainable tourism*) all raised STAT's own dictionary-copy warning and were still delivered by the autonomous pipeline. The post-test integrity fixes now apply shape, ceiling and dictionary-copy checks to every gloss, but those checks detect and flag problems rather than guaranteeing a good gloss, so every gloss must still be read and, if necessary, rewritten during Step 3 review. In the planned design glosses are not the manipulated variable, so any gloss that does appear is a potential confound: a gloss present in one experimental group but not the other, or a wrong-sense or above-level gloss in only one of them, would add a difference between the groups beyond the intended half-step of target level (Section 5.1).

### 4.3 General English norms do not model cross-linguistic lexical transfer

`wordfreq` and `cefrpy` describe English as used by English speakers and as taught in general CEFR-based courses. They do not model what the target learners bring to a text. Cross-linguistic similarity is one of the strongest facilitators of L2 vocabulary comprehension (Ringbom, 2007), and Moroccan Baccalaureate learners, with their strong academic French, recognise many French-English cognates far more easily than general CEFR rankings predict: *pollution* (French *pollution*), *industry* (*industrie*) and *vulnerable* (*vulnérable*) are transparent to such readers whatever band a general word list assigns. At the same time, false friends such as *actually* (*actuellement*, "currently"), *eventually* (*éventuellement*, "possibly") and *library* (*librairie*, "bookshop") may look familiar while being misread.

STAT models neither effect. As a result, it may:

- overestimate the difficulty of cognate-rich texts, so that a text measured at `B1` may in practice be easier for these readers;
- select, protect or gloss target items that learners already recognise through French, which would inflate apparent vocabulary gains in the experimental groups;
- replace transparent Latinate cognates with less familiar Germanic equivalents during simplification, making the text easier by English norms but harder for this population;
- treat false friends as ordinary low-difficulty items, with no warning of likely misreading.

The overlap between English and Darija or Modern Standard Arabic is far smaller and is limited largely to loanwords, so French is the main source of transfer that STAT misses. This is a structural blind spot rather than a measured effect: STAT contains no cognate or false-friend list, and no data from the target population were used to adjust its lexical estimates. Two mitigations are within the researcher's control: target words can be screened for French cognate status when they are selected, and prior French vocabulary knowledge can be measured and controlled at analysis (Section 5.2). A cognate-aware adjustment to the lexical score would be a natural extension of the instrument.

## 5. Quasi-Experimental and Pedagogical Scope Limitations

### 5.1 The planned design: a half-step level contrast

The planned empirical study presents reading stimuli to intact high school classes of roughly 30 to 40 students per group under STAT's three conditions, as documented in [`methodology_rationale.md`](methodology_rationale.md):

1. `control`: the unadapted `B2` source text;
2. `experimental_without_i_plus_1`: a rewrite aimed at the learners' `A2` baseline, with the target words protected;
3. `experimental_i_plus_1`: the same rewrite aimed one half-step higher, at `A2+`, operationalising Krashen's (1985) *i+1*.

The researcher selects the same base level, `A2`, in both experimental conditions, and the server adds the half-step for the *i+1* group (Section 6.1). The half-step of target level is intended to be the only difference between the two experimental groups. This design places three demands on the instrument and the protocol.

1. **The half-step must actually be delivered.** The contrast exists only if the two groups' texts differ in difficulty, not only in their requested targets. The stress test shows why this cannot be assumed. It evaluated only the `experimental_i_plus_1` condition at `A2+`, where 41% of texts reached the target autonomously and 56% settled at `B1`. The `experimental_without_i_plus_1` condition at `A2` was not stress-tested, and because `A2` is a harder target than `A2+` its autonomous attainment can be expected to be no better. Left unverified, many texts in both groups could land at `A2+` or `B1`, and the two conditions would overlap in delivered difficulty while differing in their logged targets. The delivered composite score and level of every stimulus must therefore be checked in Step 3, and the achieved difference between the groups (mean composite, sentence length and above-band lemmas per condition) should be reported as a manipulation check. The logged `target_level` records what was requested; the logged adapted-text scores record what was delivered, and it is the latter that supports the contrast.
2. **The half-step is close to the resolution of the index.** A half-step is 0.5 points on a heuristic, unvalidated scale (Section 3). STAT can show that the *i+1* texts are measurably harder than the baseline texts on its own components, but it cannot show that a 0.5-point difference corresponds to a difference learners perceive. A small or null difference between the two experimental groups may therefore reflect an insufficient manipulation rather than an absence of an *i+1* effect, and the thesis should interpret it with that possibility in mind.
3. **Everything else must be held constant across the two experimental groups.** The same source passages, the same protected target words and the same model must be used for both groups. Comma glossing is an opt-in, item-by-item treatment available in both experimental conditions, subject to the necessity gate, so gloss choices must be identical in both groups; the simplest and cleanest choice is to request no glosses at all, which is STAT's default. If glosses are used, the gate (an item at least two whole CEFR bands above the resolved target, that is `B2` or above for both `A2` and `A2+`, or an opaque idiom or secondary sense, with no explanation already following it) should make the same items eligible in both groups, but this should be confirmed in the Diagnosis drawer for each passage. With every drawer item on "auto", STAT glossed only 20 of 400 keywords (5.0%) in the stress test, and only when restoring a dropped keyword; such automatic glosses may differ between the two groups and must be checked (Section 4.2).

### 5.2 What STAT controls and what it cannot control

STAT controls text-level input variables: lexical difficulty and frequency, syntactic complexity and subordination, passage length within ±12%, the presence of protected target words, and the presence of appositive glosses. It logs stimulus metadata (condition, levels, model, scores, target lemmas, verification outcomes) and two reading behaviours, `reading_duration_ms` and `interaction_count`, for analysis in GNU PSPP. It cannot by itself control the classroom-level variables that determine whether a difference between groups reflects the input manipulation. These belong to the research design, and they bound the inferences the study can support.

- **Intact-group variance.** Classes are assigned to conditions as wholes, not students at random, so the design is quasi-experimental (Shadish, Cook & Campbell, 2002). If each condition is taught in one class, condition is confounded with that class's teacher, timetable, prior achievement and group dynamics, and students within a class are not independent observations. A vocabulary pre-test, analysis of covariance on post-test scores, and a description of each class's profile are needed to make group differences interpretable.
- **Statistical power.** A one-way ANOVA across three groups of 30 to 40 students has an estimated power of roughly 0.54 to 0.68 to detect a medium effect (Cohen's *f* = 0.25) at α = .05; about 53 students per group would be needed for a power of 0.80 (Cohen, 1988). A null result between the two experimental groups, which differ only by a half-step of input difficulty, would therefore be weak evidence that the treatments do not differ, and effect sizes with confidence intervals should be reported alongside significance tests.
- **Prior French vocabulary knowledge.** Because STAT does not model cognates (Section 4.3), differences in learners' French proficiency, and the cognate status of each target word, may influence recognition independently of the treatment. Measuring French vocabulary knowledge, or at least recording students' academic track, and coding target words for cognate status would allow this moderator to be controlled.
- **Short-term versus delayed retention.** STAT delivers the reading stimulus and logs the reading; it does not administer vocabulary tests. Immediate and delayed post-tests, their timing, and the form of knowledge they measure (form recognition, meaning recall, meaning recognition) must be designed and administered outside the tool. Incidental gains from a single reading are typically small and decay over time (Nation, 2001), so immediate and delayed results should not be conflated.
- **What the reading log can and cannot show.** `reading_duration_ms` and `interaction_count` measure time on the passage and taps on it. Target words are deliberately not highlighted, so neither measure indicates attention to particular words, and neither should be interpreted as noticing or processing depth.

## 6. Operational Boundaries and Stimulus Standardisation Protocol

### 6.1 The `Experimental i+1` target-level offset

In the `experimental_i_plus_1` condition, the server automatically raises the selected target by one half-step (`+0.5`) to implement *i+1*. The researcher therefore selects the **base** level, not the final one. To produce `A2+` stimuli in this condition, the researcher selects `A2`, and the automatic shift aims the rewrite directly at `A2+`. Selecting `A2+` instead would aim the rewrite at `B1`. In `experimental_without_i_plus_1` no shift is applied, so selecting `A2` aims the rewrite at `A2`. In the planned design (Section 5.1) the researcher therefore selects `A2` in both experimental conditions, and the server alone creates the half-step contrast.

This is not a hypothetical risk. The first full stress-test run passed `A2+` as the selected level, which produced an effective target of `B1`. That run was kept separately and is not part of the reported `A2+` results (68 of 100 passages reached its `B1` target, with 99.0% keyword retention). Because the condition fixes the shift on the server and the effective settings are logged, such an error is detectable in the data, but it cannot be prevented by the software. Consistent level selection across conditions is a procedural responsibility, and the study protocol should state the base level to select for each group (`A2` for both experimental groups; none for `control`, which is not rewritten).

### 6.2 Benchmark outputs versus classroom stimuli

Two kinds of output must be kept apart in the thesis.

- **Raw autonomous benchmark outputs** are the texts STAT produces with no human intervention, with every drawer option left on "auto". These are what [`STRESS_TEST_REPORT.md`](../benchmarks/results/stress_v13_100/STRESS_TEST_REPORT.md) reports. They measure system capability, including its failures, and should be cited as evidence of what the tool does on its own.
- **Researcher-verified classroom stimuli** are the texts actually given to participants. Each one is generated by STAT, inspected in Step 3, and accepted only when it meets the stimulus criteria (target band reached or justified, every target keyword present at its first occurrence, requested glosses present and correct, word count within ±12%, no verbatim source paragraphs).

The logging pipeline treats these two stages differently, and this must be reported precisely. The CSV export and the append-only database record the text as STAT generated it, in `adapted_text`, together with its measured scores, model, settings and verification outcomes. Step 3 allows a copy of the adapted passage to be polished, with word counts recalculated, but these edits are neither logged nor re-verified, and the reading view is disabled until the logged text is restored, so that participants in the reading view always see the stored `adapted_text`. A manually polished text is therefore an unrecorded stimulus unless it is documented separately.

To keep strict experimental equivalence across treatment groups, the following protocol applies:

1. Generate each stimulus in the correct condition with base level `A2` (Section 6.1), from the same source passage and target words for both experimental groups, and with identical gloss choices (by default, none; Section 5.1), so that its condition, target, model and settings are logged.
2. Review it in Step 3. Where it falls short, prefer regenerating it, or correcting the sense in Step 2 and regenerating, over editing by hand, because a regenerated text is fully logged and re-measured.
3. Where a manual edit is unavoidable, archive the final text with a reference to the original row's `ref_event_id`, re-profile it with STAT, and report the number and nature of edits per condition in the thesis.
4. Apply the same acceptance criteria and the same level of editing to both experimental groups, so that any difference between them reflects the half-step of target level and not unequal researcher intervention. Check that the delivered levels of the two groups actually differ, and report the achieved difference as a manipulation check (Section 5.1).
5. Generate all experimental stimuli with a single model (the benchmarked `qwen3.5:9b` where the hardware allows it), and do not pool stimuli generated before and after the post-stress-test integrity fixes without checking them.

These boundaries do not undermine the use of STAT in the study, but they define its role precisely. STAT is a transparent, logged and reproducible first-pass adaptation instrument that runs on a teacher's laptop. The validity of the final stimuli rests on the documented human verification that follows it, and the validity of the study's conclusions rests on the classroom design that surrounds it.

## References

- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum.
- Council of Europe. (2001). *Common European Framework of Reference for Languages: Learning, teaching, assessment*. Cambridge University Press.
- Council of Europe. (2020). *Common European Framework of Reference for Languages: Learning, teaching, assessment. Companion volume*. Council of Europe Publishing.
- Crossley, S. A., Greenfield, J., & McNamara, D. S. (2008). Assessing text readability using cognitively based indices. *TESOL Quarterly*, 42(3), 475-493.
- François, T., & Fairon, C. (2012). An "AI readability" formula for French as a foreign language. *Proceedings of the 2012 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL)*, 466-477.
- Krashen, S. D. (1985). *The Input Hypothesis: Issues and Implications*. Longman.
- Lesk, M. (1986). Automatic sense disambiguation using machine readable dictionaries. *Proceedings of SIGDOC '86*, 24-26.
- Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM*, 38(11), 39-41.
- Nation, I. S. P. (2001). *Learning Vocabulary in Another Language*. Cambridge University Press.
- North, B. (2000). *The Development of a Common Framework Scale of Language Proficiency*. Peter Lang.
- Ringbom, H. (2007). *Cross-linguistic Similarity in Foreign Language Learning*. Multilingual Matters.
- Shadish, W. R., Cook, T. D., & Campbell, D. T. (2002). *Experimental and Quasi-Experimental Designs for Generalized Causal Inference*. Houghton Mifflin.
- Xia, M., Kochmar, E., & Briscoe, T. (2016). Text readability assessment for second language learners. *Proceedings of the 11th Workshop on Innovative Use of NLP for Building Educational Applications (BEA)*, 12-22.
