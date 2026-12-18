"""Deterministic meaning checks: lost caution, lost negation, changed numbers."""

import pytest

from thesis_tool.meaning_checks import (
    NEGATION,
    added_ending,
    sentence_pairs,
    caution_in,
    lost_cautions,
    lost_negations,
    match_window,
    number_changes,
    numbers_in,
)
from thesis_tool.profiler import get_profiler


@pytest.fixture(scope="module")
def sents():
    profiler = get_profiler()
    return lambda text: list(profiler.parse(text).sents)


# --- caution (epistemic grounding) ---


def test_lost_caution_is_flagged_with_both_sentences(sents):
    source = "Many old towns may have disappeared."
    rewrite = "Many old towns disappeared."

    [loss] = lost_cautions(sents(source), sents(rewrite))

    assert loss.kind == "caution"
    assert (loss.source, loss.rewrite) == (source, rewrite)
    assert source in loss.quoted() and rewrite in loss.quoted()


@pytest.mark.parametrize(
    "rewrite",
    [
        "Many old towns may have gone.",  # kept
        "Many old towns might have gone.",  # another modal
        "Maybe many old towns disappeared.",  # accepted equivalent
        "It is possible that many old towns disappeared.",
        "We are not sure, but many old towns disappeared.",
        "Many old towns probably disappeared.",
    ],
)
def test_kept_or_equivalent_caution_is_not_flagged(sents, rewrite):
    assert lost_cautions(sents("Many old towns may have disappeared."), sents(rewrite)) == []


@pytest.mark.parametrize(
    "word", ["might", "perhaps", "possibly", "probably", "likely", "unlikely"]
)
def test_every_listed_caution_word_is_detected(sents, word):
    text = {
        "might": "The river might flood the town.",
        "likely": "The river is likely to flood the town.",
        "unlikely": "The river is unlikely to flood the town.",
    }.get(word, f"The river {word} floods the town.")
    assert caution_in(sents(text)[0])


@pytest.mark.parametrize(
    "text",
    [
        "The festival starts in May.",  # the month
        "May I leave early?",  # permission, inverted
        "You may leave now.",  # permission
        "When he was young, he could swim very fast.",  # past ability
        "He could not find the key.",  # past ability, negated
        # past perfect: the subject belongs to "been", not to the auxiliary "had"
        "Infections that had once been deadly could suddenly be cured within days.",
        "He used all his might.",  # the noun
    ],
)
def test_caution_exceptions_are_ignored(sents, text):
    assert not caution_in(sents(text)[0])


@pytest.mark.parametrize(
    "text",
    [
        "This could change the climate.",
        "It could have been worse.",
        # spaCy tags "inked" VBD, but it has no subject: not a past-tense clause
        "These could be arranged into pages, inked and pressed onto paper.",
    ],
)
def test_could_as_possibility_counts(sents, text):
    assert caution_in(sents(text)[0])


def test_caution_moved_to_another_sentence_is_still_lost(sents):
    # A raw count would match: one hedge in each text.
    source = "The bridge may close next year. The old road is open."
    rewrite = "The bridge will close next year. The old road is probably open."

    [loss] = lost_cautions(sents(source), sents(rewrite))

    assert loss.source == "The bridge may close next year."


# --- negation ---


def test_lost_negation_is_flagged(sents):
    [loss] = lost_negations(
        sents("He does not eat meat. The sky is blue."),
        sents("The sky is blue. He eats meat."),
    )
    assert (loss.source, loss.rewrite) == ("He does not eat meat.", "He eats meat.")


@pytest.mark.parametrize(
    "rewrite", ["He doesn't eat meat.", "He never eats meat.", "He rarely eats meat."]
)
def test_kept_or_weakened_negation_is_not_lost(sents, rewrite):
    assert lost_negations(sents("He does not eat meat."), sents(rewrite)) == []


@pytest.mark.parametrize("word", ["only", "just", "merely"])
def test_not_before_only_just_or_merely_is_not_a_negation(sents, word):
    source = f"This is not {word} a game; it is a sport."
    assert lost_negations(sents(source), sents("This game is also a sport.")) == []
    assert NEGATION.findall(source) == []


def test_not_only_without_a_negation_in_the_rewrite_gives_no_warning(sents):
    source = "Not only are prices high, but wages are low."
    assert lost_negations(sents(source), sents("Prices are high and wages are low.")) == []


def test_a_real_negation_beside_not_only_is_still_lost(sents):
    source = "Not only did prices rise, but wages did not."
    [loss] = lost_negations(sents(source), sents("Prices and wages rose."))
    assert loss.source == source
    assert len(NEGATION.findall(source)) == 1  # the sentence is never skipped


def test_not_only_in_a_rewrite_does_not_keep_a_real_negation(sents):
    source = "Wages did not rise last year."
    rewrite = "Not only did wages stay the same last year, but prices rose too."
    [loss] = lost_negations(sents(source), sents(rewrite))
    assert loss.rewrite == rewrite


def test_only_the_word_not_is_exempt(sents):
    # "n't just" and "not" followed by anything else still count.
    assert len(NEGATION.findall("He didn't just win. It is not, only later, done.")) == 2


def test_rarely_to_does_not_is_not_a_lost_negation(sents):
    # An extra negation stays a low-priority note, never a loss.
    assert lost_negations(sents("He rarely eats meat."), sents("He does not eat meat.")) == []


def test_negation_in_a_split_sentence_is_found_in_either_half(sents):
    source = "The farmers did not sell the old cows because the market price was low."
    rewrite = "The market price was low. So the farmers did not sell the old cows."
    assert lost_negations(sents(source), sents(rewrite)) == []


def test_negation_kept_in_the_first_half_of_a_split_sentence_is_found(sents):
    # STRESS-010 (s3_check_15), block 2, shortened: the second half shares more words
    # with the source, so the matcher picked it and the half with "never" was missed.
    source = (
        "Food waste matters. Around one third of all food produced is never eaten, "
        "either because it spoils during storage and transport or because it is "
        "thrown away in shops and homes. All the energy used to produce that food "
        "is wasted."
    )
    rewrite = (
        "Food waste matters. Around one third of all food produced is never eaten. "
        "This happens because it spoils during storage and transport or because it "
        "is thrown away in shops and homes. All the energy used to produce that food "
        "is wasted."
    )
    assert lost_negations(sents(source), sents(rewrite)) == []


def test_negation_dropped_from_both_halves_of_a_split_sentence_is_still_lost(sents):
    source = (
        "Food waste matters. Around one third of all food produced is never eaten, "
        "either because it spoils during storage and transport or because it is "
        "thrown away in shops and homes. All the energy used to produce that food "
        "is wasted."
    )
    rewrite = (
        "Food waste matters. Around one third of all food produced is eaten. "
        "This happens because it spoils during storage and transport or because it "
        "is thrown away in shops and homes. All the energy used to produce that food "
        "is wasted."
    )
    [loss] = lost_negations(sents(source), sents(rewrite))
    assert "one third of all food produced is eaten." in loss.rewrite
    assert "spoils during storage" in loss.rewrite


def test_dropped_negation_next_to_an_unrelated_negated_sentence_still_fires(sents):
    # The neighbour shares fewer than two of the source sentence's words, so it
    # cannot join the window and hide the loss.
    source = "The old bridge was not safe for heavy trucks. Children played by the river."
    rewrite = (
        "The old bridge was safe for heavy trucks. Children played. "
        "Nobody swam in the river."
    )
    [loss] = lost_negations(sents(source), sents(rewrite))
    assert loss.rewrite == "The old bridge was safe for heavy trucks."


def test_match_window_prefers_shared_words_over_position():
    contents = [{"sky", "blue"}, {"farmer", "cow", "sell"}]
    assert match_window({"farmer", "cow"}, contents, 0, 2) == (1, 1)


# --- numbers ---


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("About 7,500 people came.", {"7500"}),
        ("About 7500 people came.", {"7500"}),
        ("three dogs and twenty-five cats", {"3", "25"}),
        ("2.5 million years ago", {"2500000"}),
        ("from 1990-2000", {"1990", "2000"}),
        ("in the 1990s", {"1990"}),
        ("50% of them", {"50"}),
        ("on 12 May 1999", {"12", "1999"}),
        ("No one came. One of them left.", set()),  # "one" alone is a pronoun
        ("COVID-19 and level B2", set()),  # codes, not quantities
    ],
)
def test_numbers_are_read_as_plain_values(text, values):
    assert numbers_in(text) == values


@pytest.mark.parametrize(
    ("text", "values"),
    [
        # 1 + 1/2 = 1.5, times one billion
        ("one and a half billion people", {"1500000000"}),
        ("two and a half million years", {"2500000"}),
        ("one billion and a half visitors", {"1500000000"}),  # STRESS-056 rewrite
        # 3 x 100 + 50, never 300 and 50 apart
        ("three hundred and fifty pages", {"350"}),
        ("a hundred and twenty birds", {"120"}),
        # 1/2 x 1,000,000
        ("half a million visitors", {"500000"}),
        # a fraction is kept whole: never the numerator 2 alone
        ("two thirds of the land", {"2/3"}),
        ("two-thirds of the land", {"2/3"}),
        ("2/3 of the land", {"2/3"}),
        ("one third of all food", {"1/3"}),
        # a year said in two parts: 19 x 100 + 28
        ("in nineteen twenty-eight", {"1928"}),
        # two separate small numbers are no longer added together (5 + 6 was 11)
        ("five six-year-olds", {"5", "6"}),
        ("a dozen eggs", {"12"}),
        ("two dozen eggs", {"24"}),
        ("half a dozen eggs", {"6"}),
        ("dozens of eggs", set()),  # indefinite: a documented gap
        ("one dozen eggs", {"12"}),
        # "a" before a fraction word and "of" (or "and") is one: STRESS-017, -034, -072
        ("roughly a third of their lives", {"1/3"}),
        ("between a third and a half of them", {"1/3"}),
        ("around a quarter of adults", {"1/4"}),
        ("a third option", set()),  # an ordinal, not a fraction
        # a whole count of halves is a count, not the fraction 2/2: STRESS-037
        ("two halves of the world", {"2"}),
        ("a hundred thousand fans", {"100000"}),  # (1 x 100) x 1,000
        ("nineteen hundred and five", {"1905"}),  # 19 x 100 + 5
        # 1 x 1,000,000 + 2 x 100 x 1,000
        ("one million two hundred thousand", {"1200000"}),
    ],
)
def test_compound_number_words_are_read_as_one_value(text, values):
    assert numbers_in(text) == values


def test_fraction_kept_in_another_form_is_not_a_change():
    assert number_changes("About two thirds of farms.", "About 2/3 of farms.") == []
    assert number_changes("About two-thirds of farms.", "About two thirds of farms.") == []


def test_fraction_written_differently_from_its_numerator_is_still_a_change():
    changes = number_changes("Two thirds of farms.", "Two farms.")
    assert [c.source for c in changes] == ["lost 2/3", "added 2"]


def test_kept_numbers_pass_in_another_form():
    assert number_changes("About 7,500 people and three dogs.", "About 7500 people and 3 dogs.") == []


def test_lost_and_added_numbers_are_both_reported():
    changes = number_changes("It costs 40 dollars, 25% more.", "It costs 45 dollars, 25% more.")
    assert [c.source for c in changes] == ["lost 40", "added 45"]


def test_titles_and_citations_are_skipped():
    source = "As Smith (2010) shows in Book 7, the town grew (Jones et al., 1999, p. 4)."
    rewrite = "The town grew."
    assert number_changes(source, rewrite, ["Book 7"]) == []


def test_stop_listed_verbs_count_when_matching_sentences(sents):
    # Row 7 of the 16 December log: "last" is on spaCy's stop list, and position
    # alone paired the negated sentence with the wrong rewrite.
    source = (
        "Researchers think humans may have spoken many languages. But that linguistic "
        "abundance did not last. As states expanded, their languages spread. Many "
        "languages vanished. They used models."
    )
    rewrite = (
        "People speak many tongues. Researchers think people may have spoken many "
        "languages. But that abundance did not last forever. As states grew big, their "
        "languages spread too. This caused many tongues to disappear. Many languages "
        "vanished. They use models."
    )
    assert lost_negations(sents(source), sents(rewrite)) == []


# --- added ending (a reviewer cue, never a loss) ---


def test_a_last_sentence_sharing_no_meaning_word_is_a_possible_added_ending(sents):
    source = "The river flooded the old town in May. Many houses were damaged."
    adapted = "The river flooded the old town in May. Many houses broke. Everyone was happy."
    assert added_ending(sents(source), sents(adapted)) == "Everyone was happy."


def test_a_last_sentence_sharing_a_meaning_word_is_not_flagged(sents):
    source = "The river flooded the old town in May. Many houses were damaged."
    adapted = "The river flooded the old town in May. Many houses were hurt."
    assert added_ending(sents(source), sents(adapted)) is None


def test_a_last_sentence_without_meaning_words_is_not_flagged(sents):
    source = "The river flooded the old town in May."
    assert added_ending(sents(source), sents("The river flooded the town. That is it.")) is None


# --- sentence by sentence (the Step 3 review view) ---


def test_every_rewritten_sentence_appears_and_an_invented_one_has_no_source(sents):
    source = "The river flooded the old town in May. Many houses were damaged."
    rewrite = (
        "Everyone sang a song. The river flooded the old town in May. "
        "Many houses were damaged badly. A dog barked loudly."
    )
    pairs = sentence_pairs(sents(source), sents(rewrite))
    assert [(p.source, p.rewrite) for p in pairs] == [
        (None, ("Everyone sang a song.",)),
        ("The river flooded the old town in May.", ("The river flooded the old town in May.",)),
        ("Many houses were damaged.", ("Many houses were damaged badly.",)),
        (None, ("A dog barked loudly.",)),
    ]
    assert not any(p.weak for p in pairs)


def test_a_match_by_position_only_is_marked_weak(sents):
    [pair] = sentence_pairs(sents("Species thrive here."), sents("Animals grow very well."))
    assert pair.weak and pair.rewrite == ("Animals grow very well.",)
