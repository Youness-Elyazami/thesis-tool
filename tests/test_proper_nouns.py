from types import SimpleNamespace

import pytest

from thesis_tool.learner_glosses import (
    neutral_definition,
    short_definition,
    strip_us_qualifiers,
)
from thesis_tool.profiler import _corpus, get_profiler
from thesis_tool.proper_nouns import extended_names, place_names

RESEARCH = "Youness presented the research in Rabat and Tokyo."


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


def entities(profiler, text: str) -> dict[str, str]:
    return {ent.text: ent.label_ for ent in profiler.parse(text).ents}


# --- name lists ---


def test_place_names_cover_countries_regions_and_cities():
    places = place_names()["GPE"]

    assert {"Morocco", "Japan", "Rabat", "Tokyo", "Fes", "Casablanca"} <= places
    assert "Grand Casablanca" in places or "Casablanca-Settat" in places
    assert "Korea, Republic of" not in places  # catalogue forms are dropped


def test_curated_names_and_acronyms_are_loaded():
    curated = extended_names()

    assert {"Youness", "Younes", "Amine", "Mark", "Grace", "Imane", "Anas"} <= curated[
        "PERSON"
    ]
    assert {"UM5", "FSE", "ENS", "SLO", "UNESCO", "WHO"} <= curated["ORG"]


# --- detection ---


def test_sentence_initial_name_and_world_cities_are_proper_nouns(profiler):
    diagnosis = profiler.diagnose(RESEARCH)

    assert {"Youness", "Rabat", "Tokyo"} <= set(diagnosis.proper_nouns)
    found = entities(profiler, RESEARCH)
    assert found["Rabat"] == found["Tokyo"] == "GPE"
    assert found["Youness"] == "PERSON"


def test_detected_names_are_not_counted_in_any_band(profiler):
    diagnosis = profiler.diagnose(RESEARCH)

    rated = {lemma for found in diagnosis.lexical.cefr_examples.values() for lemma in found}
    assert not rated & {"youness", "rabat", "tokyo"}
    assert not {"youness", "rabat", "tokyo"} & set(diagnosis.lexical.cefr_examples["C2"])
    assert not {"youness", "rabat", "tokyo"} & set(profiler.words_above(RESEARCH, "A1"))


@pytest.mark.parametrize(
    "text",
    [
        "I love reading on a nice day.",
        "Nice to meet you, said the teacher.",
        "Reading is my favourite hobby.",
        "Mark the correct answers in pencil.",
        "Who wrote this sale notice about the mobile bath?",
    ],
)
def test_common_words_are_not_places_or_names(profiler, text):
    found = entities(profiler, text)

    assert not {"reading", "nice", "Reading", "Nice", "Mark", "Who"} & found.keys()
    assert not {"Reading", "Nice", "Mark", "Who"} & set(
        profiler.diagnose(text).proper_nouns
    )


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("Last summer she moved from Reading to Nice.", "Nice"),
        ("Last summer she moved from Reading to Nice.", "Reading"),
        ("The conference was held in Bath and Orange.", "Bath"),
    ],
)
def test_word_like_places_count_when_capitalised_inside_a_sentence(profiler, text, place):
    assert entities(profiler, text).get(place) == "GPE"
    assert place in profiler.diagnose(text).proper_nouns


def test_curated_word_like_name_counts_where_spacy_tags_a_name(profiler):
    assert entities(profiler, "Mark presented the findings to the class.")["Mark"] == "PERSON"


def test_acronyms_are_kept_as_names(profiler):
    text = "Students at UM5 and the FSE took part in a UNESCO project."

    assert {"UM5", "FSE", "UNESCO"} <= set(profiler.diagnose(text).proper_nouns)


def test_unlisted_rare_sentence_initial_propn_is_a_name(profiler):
    doc = profiler.parse("Zyxandra said the talk went well.")

    token = doc[0]
    if token.pos_ != "PROPN":
        pytest.skip("the tagger did not tag the word PROPN")
    assert profiler.is_name(token)


def test_sentence_initial_dictionary_word_is_not_a_name(profiler):
    doc = profiler.parse("Research shows that sleep helps memory.")

    assert not profiler.is_name(doc[0])


# --- region-neutral definitions ---


def test_public_school_resolves_to_the_neutral_definition(profiler):
    if _corpus("wordnet") is None:
        pytest.skip("WordNet is not installed")
    tokens = profiler.tokens("Her children go to a public school near the park.")

    sense = profiler.keyword_senses("public school", tokens)[0]

    assert "United States" not in sense.definition
    assert sense.definition.startswith("a government-funded school open to all students")
    assert "United States" not in sense.label


@pytest.mark.parametrize(
    ("synset", "start"),
    [
        ("public_school.n.01", "a government-funded school"),
        ("senior_high_school.n.01", "a secondary school for students typically aged 14"),
        ("college.n.02", "an institution of higher education or specialized"),
        ("football.n.01", "a team sport played with a ball"),
    ],
)
def test_us_centric_senses_are_overridden(synset, start):
    stub = SimpleNamespace(name=lambda: synset, definition=lambda: "a school in the US")
    assert neutral_definition(stub).startswith(start)


def test_other_senses_keep_their_definition_minus_us_qualifiers():
    stub = SimpleNamespace(
        name=lambda: "holiday.n.01", definition=lambda: "a legal holiday in the U.S."
    )
    assert neutral_definition(stub) == "a legal holiday"


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        ("a legal holiday in the United States", "a legal holiday"),
        ("the basic unit of money in the U.S.", "the basic unit of money"),
        (
            "a political party in America; formed in 1869",
            "a political party; formed in 1869",
        ),
        ("a cake (in the United States) made with oats", "a cake made with oats"),
        # The qualifier is the point here, so it stays.
        ("Asiatic fern introduced in America", "Asiatic fern introduced in America"),
        ("an act (illegal in the United States)", "an act (illegal in the United States)"),
        ("the largest lake in the United States", "the largest lake in the United States"),
        ("in the United States", "in the United States"),
    ],
)
def test_us_only_qualifiers_are_stripped(definition, expected):
    assert strip_us_qualifiers(definition) == expected


def test_short_glosses_drop_us_qualifiers():
    assert short_definition("a legal holiday in the United States") == "legal holiday"
