"""Descriptive text measures: diversity, overlap, recycling, connectives, sophistication."""

import re

import pytest

from thesis_tool import descriptive
from thesis_tool.descriptive import (
    CONNECTIVE_TYPE,
    adjacent_overlap,
    describe,
    exposure_differences,
    keyword_counts,
    kept_lemmas,
    mattr,
    mtld,
    repeated_pct,
    token_level,
)
from thesis_tool.profiler import CONNECTIVES, get_profiler


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


def distinct(n: int) -> list[str]:
    return [f"w{i}" for i in range(n)]


# --- MATTR-50 ---


@pytest.mark.parametrize("n", [0, 1, 49])
def test_mattr_is_blank_below_fifty_items(n):
    assert mattr(distinct(n)) is None


def test_mattr_of_fifty_distinct_items_is_one():
    # one window, 50 types / 50 tokens
    assert mattr(distinct(50)) == 1.0


def test_mattr_of_fifty_one_items_averages_two_windows():
    # window 1 = w0..w49: 50 types -> 1.00; window 2 = w1..w49 + w1: 49 types -> 0.98
    # mean (1.00 + 0.98) / 2 = 0.99
    assert mattr(distinct(50) + ["w1"]) == 0.99


def test_mattr_of_identical_items_is_one_in_fifty():
    # every window holds 1 type in 50 tokens: 0.02
    assert mattr(["same"] * 60) == 0.02


# --- MTLD (reference only) ---


def test_mtld_of_identical_items_counts_full_factors_of_ten():
    # 20 identical items: TTR is below 0.72 from the 2nd item, but a factor needs 10
    # items, so each pass has 2 factors of 10; (20 + 20) / (2 + 2) = 10.0
    assert mtld(["same"] * 20) == 10.0


def test_mtld_counts_a_partial_last_factor_in_proportion():
    # 12 identical items: one factor of 10, then 2 items with TTR 1/2 = 0.5, a partial
    # factor of (1 - 0.5) / (1 - 0.72) = 1.7857; per pass 2.7857 factors.
    # (12 + 12) / (2 x 2.7857) = 4.3077
    assert mtld(["same"] * 12) == 4.31


@pytest.mark.parametrize("items", [[], distinct(15)])
def test_mtld_is_blank_without_any_factor(items):
    # 15 distinct items never fall below 0.72 and the partial factor is (1 - 1) = 0
    assert mtld(items) is None


# --- surface overlap and recycling ---


def test_adjacent_overlap_sums_shared_types_over_second_sentence_types():
    # pairs: {a,b}->{b,c} shares 1 of 2; {b,c}->{c} shares 1 of 1; (1 + 1) / (2 + 1)
    assert adjacent_overlap([{"a", "b"}, {"b", "c"}, {"c"}]) == 0.6667


@pytest.mark.parametrize("sentences", [[], [{"a", "b"}]])
def test_adjacent_overlap_needs_two_sentences(sentences):
    assert adjacent_overlap(sentences) is None


def test_repeated_pct_counts_tokens_whose_lemma_recurs():
    # a, a recur; b does not: 2 of 3 tokens = 66.67%
    assert repeated_pct(["a", "a", "b"]) == 66.67
    assert repeated_pct(["same"] * 4) == 100.0
    assert repeated_pct([]) is None


# --- connectives ---


def test_every_connective_has_exactly_one_subtype():
    listed = re.search(r"\(\?:(.*)\)", CONNECTIVES.pattern)[1].replace(")(?!\\S", "")
    alternatives = set(re.sub(r"\(\?!.*", "", listed).split("|"))
    assert alternatives == set(CONNECTIVE_TYPE)


def test_since_and_while_are_ambiguous_but_counted(profiler):
    # 8 words: "since" and "while" are 2 connectives = 25.0 per 100 words, both ambiguous
    measures = describe(profiler, "He left since it rained, while she stayed.", [])
    assert measures["connectives_per_100"] == 25.0
    assert measures["connectives_ambiguous_per_100"] == 25.0


def test_and_or_are_left_out_of_the_second_total(profiler):
    # 8 words: "and", "or", "but" = 3 connectives (3/8 = 37.5); without and/or 1 (12.5)
    measures = describe(profiler, "Tea and cake or bread but no jam.", [])
    assert measures["connectives_per_100"] == 37.5
    assert measures["connectives_no_and_or_per_100"] == 12.5


# --- whole texts ---


def test_empty_text_has_no_measures(profiler):
    measures = describe(profiler, "", ["river"])
    assert set(measures) == set(descriptive.MEASURES)
    assert measures["target_counts"] == {"river": 0}
    assert measures["target_occurrences"] == 0
    assert all(
        measures[name] is None
        for name in descriptive.MEASURES
        if name not in ("target_counts", "target_occurrences")
    )


def test_one_sentence_has_no_adjacent_overlap(profiler):
    assert describe(profiler, "The river is wide.", [])["adjacent_content_overlap"] is None


FILLER = (
    "The village stood on a hill above a quiet valley. Farmers grew wheat, apples and "
    "beans on the slopes, and children walked to a small school each morning. In "
    "winter the roads froze, so families stored food in cellars. Old stories say that "
    "a crucial bridge once linked the village to the town near the {river}. Today "
    "visitors come to see the stone houses and the market square.{extra}"
)
NOT_FULL = ("mattr50_all", "mattr50_content", "mtld", "b2_c2_token_pct", "mean_zipf_content", "zipf_unlisted")


@pytest.mark.parametrize(
    "changed",
    [
        FILLER.format(river="rivers", extra=""),  # inflected
        FILLER.format(river="river", extra=" River. River."),  # repeated
    ],
)
def test_target_words_change_no_diversity_or_sophistication_value(profiler, changed):
    base = describe(profiler, FILLER.format(river="river", extra=""), ["river"])
    other = describe(profiler, changed, ["river"])
    assert {name: other[name] for name in NOT_FULL} == {name: base[name] for name in NOT_FULL}


def test_adding_a_target_word_changes_only_the_full_values(profiler):
    base = describe(profiler, FILLER.format(river="valley", extra=""), ["river"])
    added = describe(profiler, FILLER.format(river="valley", extra=" Rivers."), ["river"])
    assert {name: added[name] for name in NOT_FULL} == {name: base[name] for name in NOT_FULL}
    assert added["mattr50_all_full"] != base["mattr50_all_full"]
    assert added["target_occurrences"] == 1


def test_a_multi_word_target_is_removed_only_as_a_whole_phrase(profiler):
    text = "Linguistic diversity matters. Linguistic skills grow. The diversity of life is wide."
    lemmas = kept_lemmas(profiler, text, ["linguistic diversity"])
    assert lemmas.count("linguistic") == 1  # from "Linguistic skills"
    assert lemmas.count("diversity") == 1  # from "The diversity of life"
    assert "matter" in lemmas


def test_names_do_not_change_mean_zipf(profiler):
    first = describe(profiler, "Anna likes the old river.", [])
    second = describe(profiler, "Barack likes the old river.", [])
    assert first["mean_zipf_content"] == second["mean_zipf_content"]


def test_unlisted_tokens_are_skipped_and_counted(profiler):
    plain = describe(profiler, "The tall tree grew near the old river.", [])
    odd = describe(profiler, "The tall florbix grew near the old river.", [])
    # "florbix" has no wordfreq entry: left out of the mean (tree's Zipf goes with it)
    assert odd["zipf_unlisted"] == 1 and plain["zipf_unlisted"] == 0
    assert odd["mean_zipf_content"] != plain["mean_zipf_content"]
    tall_grow_old_river = describe(profiler, "The tall grew near the old river.", [])
    assert odd["mean_zipf_content"] == tall_grow_old_river["mean_zipf_content"]


def test_repeating_a_non_target_b2_word_raises_the_token_share(profiler):
    # content tokens: crucial (B2), plan (A2) -> 1 of 2 = 50%; then crucial x2, plan,
    # step (A2) -> 2 of 4 = 50%... so the repeat is checked against a single use:
    once = describe(profiler, "A crucial plan helps a team.", [])
    twice = describe(profiler, "A crucial, crucial plan helps a team.", [])
    assert twice["b2_c2_token_pct"] > once["b2_c2_token_pct"]
    # the distinct-word share does not move: one B2 type either way
    assert twice["advanced_pct_excl_targets"] == once["advanced_pct_excl_targets"]


def test_data_is_rated_as_written_as_in_session_2(profiler):
    [token] = [t for t in profiler.parse("The data were clear.") if t.lower_ == "data"]
    assert token_level(profiler, token) == "B2"  # "datum" would be C2


def test_keyword_counts_and_exposure_differences(profiler):
    counts = keyword_counts(profiler, "Rivers flood. The river is high. A lake.", ["river", "lake"])
    assert counts == {"river": 2, "lake": 1}
    assert exposure_differences({"river": 2, "lake": 1}, {"river": 2, "lake": 3}) == [
        "“lake” 1× without i+1, 3× i+1"
    ]
    assert exposure_differences(None, {"river": 1}) == []


# Composite and level of test texts, measured before Session 4 (18 December 2026):
# the descriptive measures must never move them.
@pytest.mark.parametrize(
    ("text", "composite", "level"),
    [
        ("The dog can decide to abandon a crucial, plausible and meticulous plan.", 4.28, "B2+"),
        (
            "Many old towns may have disappeared. The bridge may close next year. "
            "The old road is open.",
            1.49,
            "A1+",
        ),
        (
            "Researchers think humans may have spoken many languages. But that linguistic "
            "abundance did not last. As states expanded, their languages spread.\n\n"
            "Many languages vanished. They used models.",
            3.21,
            "B1",
        ),
    ],
)
def test_composite_scores_and_levels_do_not_change(profiler, text, composite, level):
    measured = profiler.diagnose(text)
    assert (measured.composite_score, measured.overall_level) == (composite, level)
