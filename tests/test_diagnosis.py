import pytest
from wordfreq import zipf_frequency

from thesis_tool.profiler import (
    GRANULAR_LEVELS,
    calibrate_composite,
    get_profiler,
    level_from_score,
    resolve_target_level,
)

LEVELS = ["A1", "A1+", "A2", "A2+", "B1", "B1+", "B2", "B2+", "C1", "C1+", "C2"]


def test_granular_scale_has_eleven_ordered_levels():
    assert list(GRANULAR_LEVELS) == LEVELS


@pytest.mark.parametrize(("step", "level"), list(enumerate(LEVELS)))
def test_each_half_point_score_maps_to_its_level(step, level):
    assert level_from_score(1.0 + step * 0.5) == level


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (1.24, "A1"),
        (1.25, "A1+"),
        (2.74, "A2+"),
        (2.75, "B1"),
        (-3.0, "A1"),
        (9.0, "C2"),
    ],
)
def test_score_rounds_to_nearest_step_and_clips(score, level):
    assert level_from_score(score) == level


@pytest.mark.parametrize(
    ("detected", "selected", "i_plus_1", "expected"),
    [
        ("A2", None, True, "A2+"),
        ("B2+", None, True, "C1"),
        ("A2", "B1", False, "B1"),
        ("A2", "B1", True, "B1+"),
        ("C1", "B1+", True, "B2"),
        ("A2+", None, False, "A2+"),
        ("C2", None, True, "C2"),
        ("A1", "C2", True, "C2"),
    ],
)
def test_resolve_target_level(detected, selected, i_plus_1, expected):
    assert resolve_target_level(detected, selected, i_plus_1) == expected


@pytest.mark.parametrize(
    ("detected", "selected"),
    [("D1", None), ("C2+", None), ("b1", None), ("B1", "Z9"), ("B1", ""), ("nope", "B1")],
)
def test_resolve_target_level_rejects_unknown_levels(detected, selected):
    with pytest.raises(ValueError, match="level"):
        resolve_target_level(detected, selected, True)


# --- lexical metrics ---


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


# One content word per level: dog/plan A1, decide A2, abandon B1,
# crucial B2, plausible C1, meticulous C2.
LADDER = "The dog can decide to abandon a crucial, plausible and meticulous plan."


def jargon(result):
    return {word.lemma: word for word in result.lexical.jargon_candidates}


def test_distribution_counts_unique_content_lemmas_per_band(profiler):
    result = profiler.diagnose(LADDER + " The dog can decide.")

    assert result.content_tokens == 9
    assert result.lexical.content_lemmas == 7
    assert result.lexical.cefr_distribution == {
        "A1": 2, "A2": 1, "B1": 1, "B2": 1, "C1": 1, "C2": 1,
    }
    assert result.lexical.cefr_distribution_pct["A1"] == pytest.approx(28.57)
    assert result.lexical.cefr_distribution_pct["C2"] == pytest.approx(14.29)


def test_examples_are_unique_sorted_content_lemmas_per_band(profiler):
    result = profiler.diagnose(LADDER + " The dog can decide.")

    assert result.lexical.cefr_examples == {
        "A1": ["dog", "plan"], "A2": ["decide"], "B1": ["abandon"],
        "B2": ["crucial"], "C1": ["plausible"], "C2": ["meticulous"],
    }


def test_reasoning_cites_band_shares_and_syntax(profiler):
    result = profiler.diagnose(LADDER)

    syntax = result.syntactic
    for expected in (
        "7 distinct content words, 43% are A1–A2, 14% B1 and 43% B2–C2",
        f"{syntax.mean_sentence_length} words",
        f"{syntax.clauses_per_sentence} subordinate clauses per sentence",
        f"lexical score {result.lexical_score} of 6",
        f"syntactic score {result.syntactic_score} of 6",
        f"places the text at {result.overall_level}",
    ):
        assert expected in result.reasoning


def test_reasoning_without_content_words_says_so(profiler):
    result = profiler.diagnose("It is what it is.")

    assert result.reasoning.startswith("No content words were rated")


def test_mean_zipf_is_over_unique_lemmas(profiler):
    result = profiler.diagnose("The dog saw a dog and a meticulous dog.")

    expected = sum(zipf_frequency(w, "en") for w in ("dog", "see", "meticulous")) / 3
    assert result.lexical.mean_zipf == pytest.approx(expected, abs=0.01)


def test_jargon_is_low_frequency_words_rarest_first(profiler):
    result = profiler.diagnose(
        "The dog saw a plausible mitochondrion and a meticulous plan."
    )

    words = result.lexical.jargon_candidates
    assert [w.lemma for w in words] == ["mitochondrion", "meticulous"]
    assert all(w.zipf_score < 3.5 for w in words)


@pytest.mark.parametrize(
    ("text", "lemma"),
    [("It is a plausible idea.", "plausible"), ("They comprehend it.", "comprehend")],
)
def test_frequent_c1_word_is_not_jargon(profiler, text, lemma):
    assert profiler.lookup(lemma, "VERB" if lemma == "comprehend" else "ADJ")[0].name == "C1"
    assert lemma not in jargon(profiler.diagnose(text))


@pytest.mark.parametrize(
    ("text", "lemma", "level"),
    [
        ("I lost my toothbrush.", "toothbrush", "A2"),
        ("We saw a giraffe.", "giraffe", "B1"),
    ],
)
def test_rare_word_is_jargon_whatever_its_cefr_level(profiler, text, lemma, level):
    assert jargon(profiler.diagnose(text))[lemma].cefr_level == level


def test_repeated_jargon_is_one_entry_with_all_surface_forms(profiler):
    result = profiler.diagnose(
        "The chloroplasts matter. Each chloroplast works. Study the chloroplasts."
    )

    entries = [
        w for w in result.lexical.jargon_candidates if w.lemma == "chloroplast"
    ]
    assert len(entries) == 1
    assert entries[0].surface_forms == ["chloroplasts", "chloroplast"]


def test_proper_nouns_numbers_and_urls_are_never_jargon(profiler):
    result = profiler.diagnose(
        "Zbigniew visited Ouagadougou on the 3rd, see https://example.org today."
    )

    assert not {"zbigniew", "ouagadougou", "3rd", "https://example.org"} & set(
        jargon(result)
    )


@pytest.mark.parametrize("text", ["", "   \n\n\t ", "... !!! ?"])
def test_text_without_words_has_zeroed_lexical_metrics(profiler, text):
    result = profiler.diagnose(text)

    assert result.total_tokens == 0
    assert result.content_tokens == 0
    assert result.lexical.content_lemmas == 0
    assert set(result.lexical.cefr_distribution.values()) == {0}
    assert set(result.lexical.cefr_distribution_pct.values()) == {0.0}
    assert result.lexical.mean_zipf == 0.0
    assert result.lexical.jargon_candidates == []
    assert set(map(len, result.lexical.cefr_examples.values())) == {0}
    assert result.reasoning is None


# --- syntactic metrics ---


def test_sentence_length_counts_words_per_sentence(profiler):
    result = profiler.diagnose("The dog is big. We play in the big park today!")

    assert result.syntactic.sentence_count == 2
    assert result.syntactic.mean_sentence_length == 5.5


def test_clauses_per_sentence_counts_subordinate_dependencies(profiler):
    # "because ... wanted" (mark + advcl) and "to rest" (xcomp) are 2 clauses
    # in sentence one, 0 in sentence two: 2 / 2.
    result = profiler.diagnose(
        "We stayed home because we wanted to rest. The dog is big."
    )

    assert result.syntactic.clauses_per_sentence == 1.0


def test_marked_complement_clause_is_counted_once(profiler):
    result = profiler.diagnose("I think that he is right.")

    assert result.syntactic.clauses_per_sentence == 1.0


def test_relative_clause_is_counted(profiler):
    result = profiler.diagnose("The man who lives here is kind.")

    assert result.syntactic.clauses_per_sentence == 1.0


def test_tree_depth_is_mean_of_deepest_word_per_sentence(profiler):
    # "The dog is big.": is > dog > The = 3.
    # "Dogs bark.": bark > Dogs = 2.
    result = profiler.diagnose("The dog is big. Dogs bark.")

    assert result.syntactic.mean_tree_depth == 2.5


def test_passives_are_counted_once_per_passive_verb(profiler):
    # "was written" has nsubjpass and auxpass but is one passive.
    result = profiler.diagnose("The report was written. The committee met.")

    assert result.syntactic.passives_per_sentence == 0.5


def test_complex_nominal_ratio_is_share_of_modified_head_nouns(profiler):
    # Head nouns: "growth" (modified) and "dog" (bare).
    result = profiler.diagnose("The rapid growth surprised the dog.")

    assert result.syntactic.complex_nominal_ratio == 0.5


def test_headings_and_paragraphs_are_separate_sentences(profiler):
    result = profiler.diagnose("My Garden\n\nThe dog is big\n  \nWe like the park")

    assert result.syntactic.sentence_count == 3


def test_single_newline_does_not_split_a_wrapped_sentence(profiler):
    result = profiler.diagnose("We stayed home because we\nwanted to rest.")

    assert result.syntactic.sentence_count == 1


@pytest.mark.parametrize("text", ["", "  \n\n ", "?! ..."])
def test_text_without_words_has_zeroed_syntactic_metrics(profiler, text):
    result = profiler.diagnose(text)

    assert result.syntactic.model_dump() == {
        "sentence_count": 0,
        "mean_sentence_length": 0.0,
        "clauses_per_sentence": 0.0,
        "mean_tree_depth": 0.0,
        "passives_per_sentence": 0.0,
        "complex_nominal_ratio": 0.0,
        "connective_density": 0.0,
    }


# --- composite level ---

GRADED = [
    # A1
    "I have a dog. The dog is big. We play in the park. I like my dog. He is happy.",
    # A2
    "Yesterday I went to the market with my sister. We wanted to buy some fresh "
    "fruit because our mother was making a cake. The apples were cheap, so we "
    "bought a lot of them.",
    # B1
    "Although many people enjoy living in big cities, others prefer the "
    "countryside because it is quieter. If you move to a village, you will "
    "probably need a car, since public transport is often limited.",
    # B2 / C1
    "Governments around the world are increasingly concerned about the "
    "environmental consequences of industrial growth. While some argue that "
    "economic development should take priority, scientists have repeatedly warned "
    "that ignoring pollution will eventually damage both public health and "
    "agricultural productivity.",
    # C2
    "Notwithstanding the ostensible parsimony of the proposed epistemological "
    "framework, its proponents conspicuously fail to adjudicate between competing "
    "ontological commitments, thereby perpetuating precisely those hermeneutic "
    "ambiguities that the paradigm purported to ameliorate, an omission which, "
    "given the idiosyncratic heterogeneity of the underlying corpus, vitiates any "
    "inference that might otherwise have been drawn from the ostensibly "
    "corroborative evidence.",
]


@pytest.mark.parametrize(
    ("text", "allowed"),
    list(
        zip(
            GRADED,
            [
                {"A1", "A1+"},
                {"A1+", "A2", "A2+"},
                {"A2+", "B1", "B1+"},
                {"B2", "B2+", "C1"},
                {"C1+", "C2"},
            ],
        )
    ),
    ids=["a1", "a2", "b1", "b2-c1", "c2"],
)
def test_graded_texts_land_in_expected_range(profiler, text, allowed):
    assert profiler.diagnose(text).overall_level in allowed


def test_harder_texts_get_strictly_higher_composite_scores(profiler):
    scores = [profiler.diagnose(text).composite_score for text in GRADED]

    assert scores == sorted(set(scores))


@pytest.mark.parametrize("text", GRADED)
def test_composite_weights_lexical_and_syntactic_scores(profiler, text):
    result = profiler.diagnose(text)

    assert 1.0 <= result.lexical_score <= 6.0
    assert 1.0 <= result.syntactic_score <= 6.0
    weighted = 0.6 * result.lexical_score + 0.4 * result.syntactic_score
    assert result.composite_score == pytest.approx(
        calibrate_composite(weighted), abs=0.01
    )
    assert result.overall_level == level_from_score(result.composite_score)


@pytest.mark.parametrize(
    ("weighted", "calibrated"),
    [
        (1.0, 1.0),
        (1.25, 1.25),  # A1 is not shifted
        (1.75, 2.0),  # shift phases in
        (2.25, 2.75),  # full half-band shift from here up
        (4.0, 4.5),
        (5.8, 6.0),  # capped
        (6.0, 6.0),
    ],
)
def test_calibration_shifts_scores_above_a1_up_half_a_band(weighted, calibrated):
    assert calibrate_composite(weighted) == pytest.approx(calibrated)


def test_syntax_alone_raises_the_syntactic_score(profiler):
    simple = profiler.diagnose("The dog is big. The man is old. We like the park.")
    embedded = profiler.diagnose(
        "The man who likes the dog that runs in the park said that he is old "
        "because the day was long."
    )

    assert embedded.syntactic_score > simple.syntactic_score + 1.0


def test_text_with_only_function_words_has_easiest_lexical_score(profiler):
    result = profiler.diagnose("It is me. I am here.")

    assert result.content_tokens == 0
    assert result.lexical_score == 1.0
    assert result.overall_level == "A1"
    assert result.lexical.jargon_candidates == []


@pytest.mark.parametrize("text", ["", "  \n\n ", "?! ..."])
def test_text_without_words_has_no_level(profiler, text):
    result = profiler.diagnose(text)

    assert result.lexical_score is None
    assert result.syntactic_score is None
    assert result.composite_score is None
    assert result.overall_level is None


def test_detected_level_feeds_the_target_helper(profiler):
    detected = profiler.diagnose(GRADED[0]).overall_level

    assert resolve_target_level(detected, None, True) == GRANULAR_LEVELS[
        GRANULAR_LEVELS.index(detected) + 1
    ]


# --- calibration samples (the anchors are tuned on these) ---

CALIBRATION = {
    "A1": "My name is Sara. I am ten years old. I live in a small house. My mother "
    "is a teacher. I go to school by bus.",
    "A2": "Last weekend we visited my grandparents in the village. The weather was "
    "nice, so we had lunch in the garden. After that, I helped my grandfather to "
    "feed the animals.",
    "B1": "I have been learning English for three years, and I think the hardest "
    "part is understanding native speakers when they talk quickly. Watching films "
    "with subtitles has helped me a lot, although I still miss some expressions.",
    "B2": "Remote working has become far more common in recent years. Supporters "
    "claim that it improves productivity and reduces commuting costs, whereas "
    "opponents argue that employees who rarely meet their colleagues may feel "
    "isolated and find it harder to develop their careers.",
    "C1": "Mitochondria generate most of the chemical energy needed to power a "
    "cell's biochemical reactions. This energy is stored in a small molecule called "
    "adenosine triphosphate, whose synthesis depends on a steep electrochemical "
    "gradient maintained across the inner membrane.",
}
ACADEMIC = (
    "This study interrogates the prevailing assumption that incidental vocabulary "
    "acquisition proceeds linearly with exposure, arguing instead that retention is "
    "mediated by the depth of semantic processing that learners invest during each "
    "encounter."
)


@pytest.mark.parametrize("level", CALIBRATION)
def test_calibration_sample_scores_at_its_band(profiler, level):
    assert profiler.diagnose(CALIBRATION[level]).overall_level == level


def test_academic_sample_scores_c1_or_above(profiler):
    assert profiler.diagnose(ACADEMIC).overall_level in {"C1", "C1+", "C2"}
