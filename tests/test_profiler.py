import sys
from pathlib import Path
from types import SimpleNamespace

import nltk
import pytest
from cefrpy import CEFRLevel

from fakes import FakeSynset, FakeWordNet, use_corpora
from thesis_tool import profiler as profiler_module
from thesis_tool.profiler import (
    GRANULAR_LEVELS,
    LexicalProfiler,
    american_spelling,
    get_profiler,
    infer_level_from_zipf,
    resolve_target_level,
    unwrap_lines,
)

# One content word per level: dog A1, decide A2, abandon B1,
# crucial B2, plausible C1, meticulous C2.
LADDER = "The dog can decide to abandon a crucial, plausible and meticulous plan."


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


def by_lemma(result):
    return {word.lemma: word for word in result.target_words}


@pytest.mark.parametrize(
    ("lemma", "pos", "level"),
    [
        ("dog", "NOUN", CEFRLevel.A1),
        ("decide", "VERB", CEFRLevel.A2),
        ("abandon", "VERB", CEFRLevel.B1),
        ("crucial", "ADJ", CEFRLevel.B2),
        ("plausible", "ADJ", CEFRLevel.C1),
        ("meticulous", "ADJ", CEFRLevel.C2),
    ],
)
def test_lookup_returns_dictionary_level_for_every_cefr_level(profiler, lemma, pos, level):
    found, zipf, is_inferred = profiler.lookup(lemma, pos)

    assert found == level
    assert zipf > 0
    assert is_inferred is False


@pytest.mark.parametrize(
    ("baseline", "target", "level"),
    [
        ("A1", "decide", "A2"),
        ("A2", "abandon", "B1"),
        ("B1", "crucial", "B2"),
        ("B2", "plausible", "C1"),
        ("C1", "meticulous", "C2"),
    ],
)
def test_targets_are_exactly_one_level_above_baseline(profiler, baseline, target, level):
    result = profiler.profile(LADDER, baseline)

    assert by_lemma(result)[target].cefr_level == level
    assert {word.cefr_level for word in result.target_words} == {level}


@pytest.mark.parametrize(
    ("baseline", "covered"),
    [("A1", 1), ("A2", 2), ("B1", 3), ("B2", 4), ("C1", 5)],
)
def test_coverage_counts_content_tokens_at_or_below_baseline(profiler, baseline, covered):
    # "plan" is A1, so it adds one covered token at every baseline.
    result = profiler.profile(LADDER, baseline)

    assert result.content_tokens == 7
    assert result.baseline_coverage_pct == pytest.approx((covered + 1) / 7 * 100, abs=0.01)


def test_total_tokens_excludes_punctuation_and_whitespace(profiler):
    result = profiler.profile("The   dog can decide,\n\n to abandon it!", "A1")

    assert result.total_tokens == 7
    assert result.content_tokens == 3


@pytest.mark.parametrize(
    ("zipf", "level"),
    [
        (7.0, CEFRLevel.A2),
        (5.0, CEFRLevel.A2),
        (4.99, CEFRLevel.B1),
        (4.5, CEFRLevel.B1),
        (4.49, CEFRLevel.B2),
        (4.0, CEFRLevel.B2),
        (3.99, CEFRLevel.C2),
        (0.0, CEFRLevel.C2),
    ],
)
def test_zipf_fallback_band_boundaries(zipf, level):
    assert infer_level_from_zipf(zipf) == level


def test_oov_mid_frequency_word_is_inferred_b2(profiler):
    result = profiler.profile("I heard the podcast yesterday.", "B1")

    podcast = by_lemma(result)["podcast"]
    assert podcast.cefr_level == "B2"
    assert podcast.is_inferred is True
    assert 4.0 <= podcast.zipf_score < 5.0


def test_oov_high_frequency_word_is_inferred_a2(profiler):
    result = profiler.profile("I saw the website yesterday.", "A1")

    website = by_lemma(result)["website"]
    assert website.cefr_level == "A2"
    assert website.is_inferred is True
    assert website.zipf_score >= 5.0


def test_oov_below_four_is_inferred_c2(profiler):
    level, zipf, is_inferred = profiler.lookup("chatbot", "NOUN")

    assert (level, is_inferred) == (CEFRLevel.C2, True)
    assert zipf < 4.0


def test_non_word_is_inferred_c2_and_ranked_last(profiler):
    result = profiler.profile("It was a meticulous and blorptastic idea.", "C1")

    assert [word.lemma for word in result.target_words] == ["meticulous", "blorptastic"]
    assert result.target_words[-1].zipf_score == 0.0
    assert result.target_words[-1].is_inferred is True


def test_dictionary_word_is_not_flagged_inferred(profiler):
    result = profiler.profile(LADDER, "B1")

    assert by_lemma(result)["crucial"].is_inferred is False


def test_targets_are_ranked_by_zipf_descending(profiler):
    result = profiler.profile(
        "A meticulous, candid and daunting review of an ephemeral trend.", "C1"
    )

    scores = [word.zipf_score for word in result.target_words]
    assert len(scores) >= 3
    assert scores == sorted(scores, reverse=True)


def test_repeated_lemma_is_one_target_with_all_surface_forms(profiler):
    result = profiler.profile(
        "Environments matter. The environment changes. Protect the environment.", "B1"
    )

    environment = [w for w in result.target_words if w.lemma == "environment"]
    assert len(environment) == 1
    assert environment[0].surface_forms == ["environments", "environment"]
    assert environment[0].pos == "NOUN"
    assert result.i_plus_1_density_pct == pytest.approx(
        3 / result.content_tokens * 100, abs=0.01
    )


def test_level_depends_on_part_of_speech(profiler):
    # "water" is B2 as a verb and A1 as a noun.
    result = profiler.profile("They water the plants. The water is cold.", "B1")

    water = by_lemma(result)["water"]
    assert water.pos == "VERB"
    assert water.surface_forms == ["water"]
    assert result.i_plus_1_density_pct == pytest.approx(
        1 / result.content_tokens * 100, abs=0.01
    )


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_empty_text_gives_zeroed_result(profiler, text):
    result = profiler.profile(text, "B1")

    assert result.model_dump() == {
        "total_tokens": 0,
        "content_tokens": 0,
        "baseline_coverage_pct": 0.0,
        "i_plus_1_density_pct": 0.0,
        "target_words": [],
    }


def test_all_proper_nouns_have_no_content_tokens(profiler):
    result = profiler.profile("London, Paris and Tokyo.", "A1")

    assert result.total_tokens == 4
    assert result.content_tokens == 0
    assert result.baseline_coverage_pct == 0.0
    assert result.i_plus_1_density_pct == 0.0
    assert result.target_words == []


def test_stopwords_punctuation_and_numbers_are_not_content(profiler):
    # "3rd" is tagged ADJ by spaCy but contains a digit.
    result = profiler.profile("She was on the 3rd, with 20 of them!", "A1")

    assert result.content_tokens == 0


@pytest.mark.parametrize("baseline", ["C2+", "D1", "", "b1"])
def test_invalid_baseline_is_rejected(profiler, baseline):
    with pytest.raises(ValueError, match="baseline"):
        profiler.profile("A dog.", baseline)


@pytest.mark.parametrize(
    ("baseline", "covered", "target_level"),
    [
        ("A1+", 1, "A2"),
        ("A2+", 2, "B1"),
        ("B1+", 3, "B2"),
        ("B2+", 4, "C1"),
        ("C1+", 5, "C2"),
    ],
)
def test_half_level_covers_and_targets_like_its_lower_level(
    profiler, baseline, covered, target_level
):
    result = profiler.profile(LADDER, baseline)

    assert result.baseline_coverage_pct == pytest.approx((covered + 1) / 7 * 100, abs=0.01)
    assert {word.cefr_level for word in result.target_words} == {target_level}


def test_c2_baseline_covers_everything_and_has_no_targets(profiler):
    result = profiler.profile(LADDER, "C2")

    assert result.baseline_coverage_pct == 100.0
    assert result.i_plus_1_density_pct == 0.0
    assert result.target_words == []


@pytest.mark.parametrize("detected", GRANULAR_LEVELS)
def test_resolved_target_level_is_a_valid_baseline(profiler, detected):
    target = resolve_target_level(detected, None, True)

    assert profiler.profile(LADDER, target).content_tokens == 7


def test_profiler_is_loaded_once():
    assert get_profiler() is get_profiler()


# --- British-to-American orthography ---


@pytest.mark.parametrize(
    ("british", "american"),
    [
        ("colour", "color"), ("behaviour", "behavior"), ("colourful", "colorful"),
        ("neighbourhood", "neighborhood"), ("favourite", "favorite"),
        ("organise", "organize"), ("organised", "organized"),
        ("organising", "organizing"), ("organisation", "organization"),
        ("analyse", "analyze"), ("centre", "center"), ("centred", "centered"),
        ("theatres", "theaters"), ("kilometre", "kilometer"), ("fibre", "fiber"),
        ("anaesthetic", "anesthetic"), ("paediatric", "pediatric"),
        ("orthopaedic", "orthopedic"), ("haemorrhage", "hemorrhage"),
        ("leukaemia", "leukemia"), ("oestrogen", "estrogen"), ("foetus", "fetus"),
        ("diarrhoea", "diarrhea"), ("manoeuvre", "maneuver"),
        ("manoeuvring", "maneuvering"), ("travelling", "traveling"),
        ("programme", "program"), ("defence", "defense"), ("grey", "gray"),
        ("jewellery", "jewelry"), ("fulfil", "fulfill"),
    ],
)
def test_british_spelling_is_normalized(british, american):
    assert american_spelling(british) == american


@pytest.mark.parametrize(
    "word",
    [
        "four", "hour", "your", "tour", "pour", "flour", "contour", "detour",
        "glamour", "more", "here", "acre", "genre", "massacre", "mediocre",
        "rise", "wise", "advise", "promise", "exercise", "surprise", "enterprise",
        "advertise", "expertise", "otherwise", "prise", "color", "organize",
        "greyhound", "shoestring",
    ],
)
def test_words_that_only_look_british_are_left_alone(word):
    assert american_spelling(word) == word


@pytest.mark.parametrize(
    ("british", "american", "pos"),
    [
        ("haemorrhage", "hemorrhage", "NOUN"),
        ("leukaemia", "leukemia", "NOUN"),
        ("anaemia", "anemia", "NOUN"),
        ("anaesthesia", "anesthesia", "NOUN"),
        ("tyre", "tire", "NOUN"),
    ],
)
def test_british_lemma_is_rated_like_the_american_one(profiler, british, american, pos):
    level, _, is_inferred = profiler.lookup(british, pos)

    assert level == profiler.lookup(american, pos)[0]
    assert level < CEFRLevel.C2
    assert is_inferred is False


def test_british_and_american_texts_have_the_same_cefr_distribution(profiler):
    british = profiler.diagnose("Doctors treated leukaemia, anaemia and a haemorrhage.")
    american = profiler.diagnose("Doctors treated leukemia, anemia and a hemorrhage.")

    assert british.lexical.cefr_distribution == american.lexical.cefr_distribution


def test_targets_keep_the_british_lemma_from_the_text(profiler):
    result = profiler.profile("The patient has anaemia.", "B2")

    assert by_lemma(result)["anaemia"].cefr_level == "C1"


# --- hard-wrapped input ---


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("A dog\nran.", "A dog ran."),
        ("A dog \r\n   ran\n\tfast.", "A dog ran fast."),
        ("One\nline.\n\nTwo\nline.", "One line.\n\nTwo line."),
        ("One.\n\n\nTwo.\n \n  Three.", "One.\n\n\nTwo.\n \n  Three."),
        ("", ""),
    ],
)
def test_single_newlines_are_joined_and_paragraph_breaks_kept(raw, clean):
    assert unwrap_lines(raw) == clean
    assert unwrap_lines(clean) == clean


@pytest.mark.parametrize(
    ("method", "arguments"), [("diagnose", ()), ("profile", ("B1",))]
)
def test_wrapped_text_is_measured_like_unwrapped_text(profiler, method, arguments):
    wrapped = "The dog can decide to\nabandon a crucial and\nmeticulous plan."
    measure = getattr(profiler, method)

    assert measure(wrapped, *arguments) == measure(
        wrapped.replace("\n", " "), *arguments
    )


# --- non-target lexical ceiling ---


@pytest.mark.parametrize(
    ("target", "above"),
    [
        ("A2", {"abandon": "B1", "crucial": "B2", "plausible": "C1", "meticulous": "C2"}),
        ("A2+", {"abandon": "B1", "crucial": "B2", "plausible": "C1", "meticulous": "C2"}),
        ("B1", {"crucial": "B2", "plausible": "C1", "meticulous": "C2"}),
        ("C1+", {"meticulous": "C2"}),
        ("C2", {}),
    ],
)
def test_words_above_are_strictly_over_the_target_band(profiler, target, above):
    assert profiler.words_above(LADDER, target) == above


def test_words_above_lists_each_lemma_once(profiler):
    text = "They abandoned the dog.\n\nWe abandon the plan."

    assert profiler.words_above(text, "A2") == {"abandon": "B1"}


def test_proper_nouns_and_names_inside_a_sentence_are_not_flagged(profiler):
    text = "Columbus sailed west. Many people in the Nordic region like Columbus."

    above = profiler.words_above(text, "A1")

    assert "nordic" not in above and "columbus" not in above
    assert above["region"] == "B1"


def test_a_name_opening_a_sentence_is_recognised_from_the_source(profiler):
    text = "Nordic nations like the plan."

    assert profiler.words_above(text, "A2", names_from="We like the Nordic plan.") == {}
    # A demonym is known from the gazetteer, so it needs no other evidence.
    assert profiler.words_above(text, "A2") == {}


def test_a_sentence_opening_word_without_name_evidence_is_flagged(profiler):
    assert profiler.words_above("Meticulous nations like the plan.", "A2") == {
        "meticulous": "C2"
    }


@pytest.mark.parametrize(
    "text",
    [
        "Water\n\nAbundant water helps the dog.",
        "We see water. Abundant water helps the dog.",
        'We read: "Abundant water helps the dog."',
    ],
)
def test_a_capital_forced_by_position_does_not_make_a_name(profiler, text):
    assert profiler.words_above(text, "A2") == {"abundant": "B1"}


def test_protected_keywords_are_not_flagged(profiler):
    above = profiler.words_above(LADDER, "B1", ["Plausible", "meticulous plan"])

    assert above == {"crucial": "B2"}


@pytest.mark.parametrize(
    ("text", "keyword"),
    [
        ("They analysed the plan.", "analyze"),
        ("They analyzed the plan.", "analyse"),
        ("We like the organisations.", "organization"),
    ],
)
def test_protected_keywords_match_inflections_and_both_spellings(profiler, text, keyword):
    assert profiler.words_above(text, "A2", [keyword]) == {}


def test_a_word_that_only_resembles_a_keyword_is_flagged(profiler):
    above = profiler.words_above("We like the organisation.", "A2", ["organise"])

    assert above == {"organisation": "B1"}


def test_words_above_rejects_an_unknown_level(profiler):
    with pytest.raises(ValueError, match="level"):
        profiler.words_above(LADDER, "D1")


# --- offline corpora: safe lazy loading ---


class MissingCorpus:
    def ensure_loaded(self):
        raise LookupError("corpus not installed")


@pytest.mark.parametrize("name", ["wordnet", "names"])
def test_missing_nltk_data_loads_as_none(monkeypatch, name):
    monkeypatch.setattr(f"nltk.corpus.{name}", MissingCorpus())
    profiler_module._corpus.cache_clear()

    try:
        assert profiler_module._corpus(name) is None
    finally:
        profiler_module._corpus.cache_clear()


def test_profiler_works_without_any_nltk_data(monkeypatch):
    use_corpora(monkeypatch)
    offline = LexicalProfiler()

    diagnosis = offline.diagnose("Yesterday I tried a McMuffin with a Blorptastic sauce.")

    assert diagnosis.overall_level is not None
    assert diagnosis.proper_nouns == ["McMuffin", "Blorptastic"]
    assert offline.synonym_hints("They abandon it.", ["abandon"], "A2") == {}


@pytest.mark.parametrize("name", ["wordnet", "names"])
def test_bundled_nltk_data_is_found_before_any_other_copy(name):
    bundled = Path(profiler_module.__file__).resolve().parent / "data" / "nltk_data"

    found = Path(str(nltk.data.find(f"corpora/{name}")))

    assert nltk.data.path[0] == str(bundled)
    assert found == bundled / "corpora" / name


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_shared_write_bits_that_nltk_refuses_are_cleared(tmp_path):
    from thesis_tool import _make_private

    corpus = tmp_path / "corpora" / "names"
    corpus.mkdir(parents=True)
    (corpus / "male.txt").write_text("Adam\n")
    for path in (tmp_path, tmp_path / "corpora", corpus, corpus / "male.txt"):
        path.chmod(0o775 if path.is_dir() else 0o664)  # as under umask 002

    _make_private(tmp_path)

    assert all(not path.stat().st_mode & 0o022 for path in (tmp_path, *tmp_path.rglob("*")))


def test_download_fetches_both_corpora_into_the_environment(monkeypatch, capsys):
    asked = []
    use_corpora(monkeypatch)
    monkeypatch.setattr(
        "nltk.download",
        lambda name, **options: asked.append((name, options["download_dir"])) or False,
    )

    profiler_module.download_corpora()  # offline: reports, never raises

    folder = str(Path(sys.prefix, "nltk_data"))
    assert asked == [("wordnet", folder), ("names", folder)]
    assert "wordnet" in capsys.readouterr().out


def test_download_skips_installed_corpora(monkeypatch):
    use_corpora(monkeypatch, wordnet=object(), names=object())
    monkeypatch.setattr("nltk.download", lambda *a, **k: pytest.fail("downloaded"))

    profiler_module.download_corpora()


# --- proper nouns and brands ---

BRANDS = "Yesterday I ordered a McMuffin and a Whopper at the Nordic diner."


def rated_lemmas(diagnosis):
    return set().union(*diagnosis.lexical.cefr_examples.values())


def test_brands_and_demonyms_are_not_rated_as_vocabulary(profiler):
    diagnosis = profiler.diagnose(BRANDS)

    assert not {"mcmuffin", "whopper", "nordic"} & rated_lemmas(diagnosis)
    assert {"yesterday", "order", "diner"} <= rated_lemmas(diagnosis)
    assert diagnosis.proper_nouns == ["McMuffin", "Whopper", "Nordic"]
    assert not {"mcmuffin", "whopper", "nordic"} & set(
        profiler.words_above(BRANDS, "A1")
    )


def test_a_known_brand_opening_a_sentence_is_recognised(profiler):
    text = "Whopper sales rose quickly."

    assert "whopper" not in rated_lemmas(profiler.diagnose(text))
    assert "whopper" not in profiler.words_above(text, "A2")


def test_multiword_brands_are_listed_as_one_name(profiler):
    diagnosis = profiler.diagnose("We often eat at Burger King after work.")

    assert diagnosis.proper_nouns == ["Burger King"]


def test_unknown_capitalised_word_inside_a_sentence_is_a_name(profiler):
    diagnosis = profiler.diagnose("We tried the new Blorptastic sauce.")

    assert "blorptastic" not in rated_lemmas(diagnosis)
    assert diagnosis.proper_nouns == ["Blorptastic"]


@pytest.mark.parametrize(
    "text", ["Blorptastic ideas help us.", "We like blorptastic ideas."]
)
def test_unknown_word_without_name_evidence_stays_rated(profiler, text):
    assert profiler.words_above(text, "A2") == {"blorptastic": "C2"}


def test_plain_text_has_no_proper_nouns(profiler):
    assert profiler.diagnose(LADDER).proper_nouns == []


def test_title_case_headings_are_not_listed_as_names(profiler):
    # spaCy reads such headings as organisations or buildings.
    text = "Cheap Meals and Short Time\n\nMany families like them."

    assert profiler.diagnose(text).proper_nouns == []


def test_a_hyphenated_name_stays_whole(profiler):
    text = "We drink cold Coca-Cola at lunch."

    assert profiler.diagnose(text).proper_nouns == ["Coca-Cola"]


def test_brands_are_left_out_of_the_coverage_profile(profiler):
    plain = profiler.profile("I ordered a sandwich.", "A1")
    branded = profiler.profile("I ordered a Whopper sandwich.", "A1")

    assert branded.content_tokens == plain.content_tokens


# --- everyday words cefrpy lacks or rates C2 ---


@pytest.mark.parametrize(
    ("lemma", "pos", "level"),
    [
        ("anytime", "ADV", CEFRLevel.B1),  # listed: Zipf is below the threshold
        ("combo", "NOUN", CEFRLevel.B1),
        ("gonna", "VERB", CEFRLevel.A2),  # cefrpy C2, Zipf above 5
    ],
)
def test_everyday_words_are_not_left_at_c2(profiler, lemma, pos, level):
    found, _, is_inferred = profiler.lookup(lemma, pos)

    assert (found, is_inferred) == (level, True)


def test_rare_dictionary_c2_words_stay_c2(profiler):
    level, zipf, is_inferred = profiler.lookup("meticulous", "ADJ")

    assert (level, is_inferred) == (CEFRLevel.C2, False)
    assert zipf < 4.5


# --- NGSL and NAWL coverage ---

FAMILIES = "The dog ran. The McMuffin proves our hypotheses."


def test_coverage_counts_word_family_members(tmp_path):
    (tmp_path / "ngsl.csv").write_text(
        "# headword, forms\nthe\ndog,dogs,,\nrun,runs,running,ran\n", encoding="utf-8"
    )
    (tmp_path / "nawl.csv").write_text("hypothesis hypotheses\n", encoding="utf-8")

    lexical = LexicalProfiler(wordlist_dir=tmp_path).diagnose(FAMILIES).lexical

    # 7 words once the brand is left out; "The", "dog", "ran" and "The" are NGSL.
    assert lexical.ngsl_coverage_pct == 57.14
    assert lexical.nawl_coverage_pct == 14.29


def test_coverage_matches_both_spellings(tmp_path):
    (tmp_path / "ngsl.csv").write_text("color\n", encoding="utf-8")

    lexical = LexicalProfiler(wordlist_dir=tmp_path).diagnose("Colour.").lexical

    assert lexical.ngsl_coverage_pct == 100.0


def test_a_word_list_saved_in_windows_encoding_is_read(tmp_path):
    # The official NAWL file is Windows-1252, not UTF-8.
    (tmp_path / "nawl.csv").write_bytes("regime,régime\r\n".encode("cp1252"))

    lexical = LexicalProfiler(wordlist_dir=tmp_path).diagnose("A régime.").lexical

    assert lexical.nawl_coverage_pct == 50.0


def test_the_official_lists_are_bundled(profiler):
    lexical = profiler.diagnose("The dog has abdominal pain.").lexical

    # "the", "dog", "has" and "pain" are NGSL; "abdominal" is NAWL.
    assert lexical.ngsl_coverage_pct == 80.0
    assert lexical.nawl_coverage_pct == 20.0


def test_supplementary_numbers_count_as_ngsl(profiler):
    lexical = profiler.diagnose("We have two hundred dogs.").lexical

    assert lexical.ngsl_coverage_pct == 100.0


@pytest.mark.parametrize(
    ("files", "coverage"),
    [
        ({"ngsl.csv": "dogs\n", "ngsl_sup.csv": "two,twos\n"}, 100.0),
        ({"ngsl.csv": "dogs\n"}, 50.0),
        ({"ngsl_sup.csv": "two,twos\n"}, None),  # a supplement is not the list
    ],
)
def test_the_supplement_only_extends_the_ngsl(tmp_path, files, coverage):
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8-sig")

    lexical = LexicalProfiler(wordlist_dir=tmp_path).diagnose("Two dogs.").lexical

    assert lexical.ngsl_coverage_pct == coverage


def test_coverage_is_unknown_without_the_word_lists(tmp_path):
    lexical = LexicalProfiler(wordlist_dir=tmp_path).diagnose(LADDER).lexical

    assert lexical.ngsl_coverage_pct is None
    assert lexical.nawl_coverage_pct is None


# --- connective density ---


@pytest.mark.parametrize(
    ("text", "density"),
    [
        ("The dog ran and the cat sat, but we stayed because it rained.", 0.2308),
        ("We like fruit, for example apples.", 0.1667),  # one phrase, six words
        ("The dog is so big.", 0.0),  # an intensifier
        ("He left after lunch.", 0.0),  # a preposition
    ],
)
def test_connective_density_is_connectives_per_word(profiler, text, density):
    assert profiler.diagnose(text).syntactic.connective_density == density


# --- corpus-backed synonym hints ---


def test_hints_are_verified_words_at_or_below_the_target(profiler, monkeypatch):
    senses = [
        FakeSynset(
            ["abandon", "vacate", "give_up", "leave"],
            hypernyms=[FakeSynset(["Go", "go"])],
        )
    ]
    use_corpora(monkeypatch, wordnet=FakeWordNet({("abandon", "v"): senses}))

    hints = profiler.synonym_hints("They abandoned it.", ["abandon"], "A2")

    assert hints == {"abandon": ["leave"]}  # never the broader "go"


def test_a_hint_rarer_than_the_word_it_replaces_is_never_offered(profiler, monkeypatch):
    # cefrpy rated "subsequent" and "advanced" low enough to be offered for "later";
    # a rarer word is a harder word, whatever its part-of-speech rating says.
    ratings = {
        "abandon": (CEFRLevel.B1, 4.5, False),
        "desert": (CEFRLevel.A1, 4.2, False),  # rated A1 but rarer than "abandon"
        "leave": (CEFRLevel.A2, 5.3, False),
    }
    monkeypatch.setattr(profiler, "lookup", lambda word, pos: ratings[word])
    senses = [FakeSynset(["abandon", "desert", "leave"])]
    use_corpora(monkeypatch, wordnet=FakeWordNet({("abandon", "v"): senses}))

    hints = profiler.synonym_hints("They abandoned it.", ["abandon"], "A2")

    assert hints == {"abandon": ["leave"]}


def test_noun_hints_never_climb_to_a_vague_parent(profiler, monkeypatch):
    senses = [
        FakeSynset(
            ["scientist"],
            hypernyms=[FakeSynset(["person", "individual"])],
            lexname="noun.person",
        )
    ]
    use_corpora(monkeypatch, wordnet=FakeWordNet({("scientist", "n"): senses}))

    assert profiler.synonym_hints("The scientist left.", ["scientist"], "A2") == {}


def test_a_word_that_rarely_has_this_sense_is_not_offered(profiler, monkeypatch):
    sense = FakeSynset(["comprehend", "cover", "understand"])
    other = [FakeSynset(["lid"]), FakeSynset(["hide"]), FakeSynset(["protect"])]
    use_corpora(
        monkeypatch,
        wordnet=FakeWordNet(
            {("comprehend", "v"): [sense], ("cover", "v"): [*other, sense]}
        ),
    )

    hints = profiler.synonym_hints("We comprehend it.", ["comprehend"], "A2")

    assert hints == {"comprehend": ["understand"]}


def test_adjective_hints_use_similar_senses(profiler, monkeypatch):
    senses = [
        FakeSynset(["meticulous"], similar=[FakeSynset(["careful", "punctilious"])])
    ]
    use_corpora(monkeypatch, wordnet=FakeWordNet({("meticulous", "a"): senses}))

    hints = profiler.synonym_hints("A meticulous plan.", ["meticulous"], "A2")

    assert hints == {"meticulous": ["careful"]}


@pytest.mark.skipif(
    profiler_module._corpus("wordnet") is None, reason="WordNet is not installed"
)
def test_real_wordnet_hints_stay_within_the_target(profiler):
    hints = profiler.synonym_hints(
        "They must abandon the difficult task.", ["abandon"], "A2"
    )

    assert hints["abandon"]
    assert all(
        profiler.lookup(word, "VERB")[0] <= CEFRLevel.A2 for word in hints["abandon"]
    )


# --- concrete one-band allowance and surface names ---


def test_concrete_nouns_may_sit_one_band_above_the_target(profiler, monkeypatch):
    concrete = FakeSynset(["scientist"], lexname="noun.person")
    abstract = FakeSynset(["concept"], lexname="noun.cognition")
    use_corpora(
        monkeypatch,
        wordnet=FakeWordNet({("scientist", "n"): [concrete], ("concept", "n"): [abstract]}),
    )
    levels = {"scientist": CEFRLevel.B1, "concept": CEFRLevel.B1}
    monkeypatch.setattr(
        profiler, "lookup", lambda lemma, pos: (levels[lemma], 4.0, False)
    )

    assert profiler.words_above("The scientist has a concept.", "A2") == {
        "concept": "B1"
    }


def test_concrete_nouns_two_bands_above_or_c1_stay_flagged(profiler, monkeypatch):
    sense = FakeSynset(["scientist"], lexname="noun.person")
    use_corpora(monkeypatch, wordnet=FakeWordNet({("scientist", "n"): [sense]}))
    for level, target in ((CEFRLevel.B2, "A2"), (CEFRLevel.C1, "B2")):
        monkeypatch.setattr(
            profiler, "lookup", lambda lemma, pos, level=level: (level, 4.0, False)
        )
        assert profiler.words_above("The scientist.", target) == {
            "scientist": level.name
        }


def test_non_noun_one_band_above_is_still_flagged(profiler, monkeypatch):
    use_corpora(monkeypatch, wordnet=FakeWordNet({}))
    monkeypatch.setattr(
        profiler, "lookup", lambda lemma, pos: (CEFRLevel.B1, 4.0, False)
    )

    assert profiler.words_above("They abandon it.", "A2") == {"abandon": "B1"}


def test_possessive_brand_names_keep_their_surface_form(profiler):
    diagnosis = profiler.diagnose("McDonald's and Burger King's burgers taste good.")

    assert diagnosis.proper_nouns == ["McDonald's", "Burger King's"]


# --- word sense disambiguation and polysemy depth ---

ADJ_CONTENT = "She was content with the small salary."
NOUN_CONTENT = "The content of the report was dull."
FINANCE_BANK = "The bank approved the loan and the money was deposited."
RIVER_BANK = "They walked along the river bank and fished from it."


def sense(profiler, text: str, lemma: str):
    token = next(t for t in profiler.tokens(text) if t.lemma_.lower() == lemma)
    return profiler.sense_of(token)


def test_content_is_resolved_by_pos_adjective_versus_noun(profiler):
    adjective = sense(profiler, ADJ_CONTENT, "content")
    noun = sense(profiler, NOUN_CONTENT, "content")

    assert (adjective.pos, noun.pos) == ("ADJ", "NOUN")
    assert "satisf" in adjective.definition
    assert "included" in noun.definition
    assert adjective.synset != noun.synset


def test_bank_is_resolved_within_one_pos_by_sentence_context(profiler):
    river = sense(profiler, RIVER_BANK, "bank")
    money = sense(profiler, FINANCE_BANK, "bank")

    assert river.pos == money.pos == "NOUN"
    assert "sloping land" in river.definition and river.rank == 1
    assert "financial institution" in money.definition and money.secondary
    assert money.polysemous and river.label.startswith("NOUN: sloping land")


def test_cross_pos_use_is_flagged(profiler):
    assert sense(profiler, ADJ_CONTENT, "content").cross_pos
    assert not sense(profiler, NOUN_CONTENT, "content").cross_pos


def test_senses_are_unavailable_without_wordnet(profiler, monkeypatch):
    use_corpora(monkeypatch)

    assert sense(profiler, RIVER_BANK, "bank") is None
    assert profiler.polysemy_profile(RIVER_BANK).polysemy_score is None


def test_polysemy_profile_counts_polysemous_and_secondary_usages(profiler):
    finance = profiler.polysemy_profile(FINANCE_BANK)
    river = profiler.polysemy_profile(RIVER_BANK)

    assert finance.polysemous_words >= 1 and finance.secondary_usages >= 1
    assert 0 < (finance.polysemy_score or 0) <= 100
    assert river.polysemous_words >= 1


# --- multi-word lexemes, idioms and phrasal verbs ---


def mwes(profiler, text):
    return {m.phrase: m for m in profiler.mwe_profile(text).expressions}


def test_a_contiguous_idiom_is_one_lexical_unit_with_a_gloss(profiler):
    found = mwes(profiler, "The film was out of this world.")

    idiom = found["out of this world"]
    assert (idiom.kind, idiom.pos, idiom.surface) == (
        "idiom", "ADJ", "out of this world"
    )
    assert idiom.definition == "extremely good"
    assert list(found) == ["out of this world"]  # not "of this" or "this world"


def test_wordnet_compounds_are_matched_on_lemmas_in_any_inflection(profiler):
    found = mwes(profiler, "They sat down and ate hot dogs.")

    assert found["sit down"].surface == "sat down"
    assert found["hot dog"].surface == "hot dogs"


def test_contiguous_and_separable_phrasal_verbs_are_single_lexemes(profiler):
    contiguous = mwes(profiler, "He gave up.")["give up"]
    separable = mwes(profiler, "She turned it down.")["turn down"]

    assert contiguous.kind == separable.kind == "phrasal verb"
    assert separable.surface == "turned it down"
    assert "refuse" in separable.definition
    assert mwes(profiler, "She turned the offer down.")["turn down"].surface == (
        "turned the offer down"
    )


def test_a_phrasal_verb_is_not_counted_twice(profiler):
    assert profiler.mwe_profile("He sat down.").mwe_count == 1


def test_a_verb_with_a_preposition_is_not_a_lexeme(profiler):
    assert mwes(profiler, "We went to the shop.") == {}


def test_mwe_density_is_expressions_per_100_words(profiler):
    profile = profiler.mwe_profile("He gave up. It was out of this world.")  # 9 words

    assert profile.mwe_count == 2
    assert profile.mwe_density == round(2 / 9 * 100, 2)


def test_a_text_without_expressions_has_zero_density(profiler):
    profile = profiler.mwe_profile("The dog barked.")

    assert (profile.mwe_count, profile.mwe_density) == (0, 0.0)


def test_names_are_not_multi_word_lexemes(profiler, monkeypatch):
    use_corpora(
        monkeypatch,
        wordnet=FakeWordNet({
            ("ice_cream", "n"): [FakeSynset(["ice_cream"], definition="a frozen dessert")],
            ("New_York", "n"): [FakeSynset(["New_York"], definition="a city")],
        }),
    )

    found = mwes(profiler, "We ate ice cream in New York.")

    assert list(found) == ["ice cream"]
    assert found["ice cream"].definition == "a frozen dessert"


def test_a_separable_keyword_is_found_across_its_object(profiler):
    tokens = profiler.tokens("She turned the offer down at once.")

    (window,) = profiler.occurrences("turn down", tokens)

    assert [t.text for t in window] == ["turned", "down"]


def test_mwes_are_unavailable_without_wordnet(profiler, monkeypatch):
    use_corpora(monkeypatch)

    profile = profiler.mwe_profile("He gave up. It was out of this world.")

    assert profile.expressions == []
    assert profile.mwe_count is None and profile.mwe_density is None


def test_a_damaged_wordnet_leaves_mwes_unavailable(profiler, monkeypatch):
    class Damaged:
        def all_lemma_names(self):
            raise OSError("corrupt corpus")

    use_corpora(monkeypatch, wordnet=Damaged())

    assert profiler.mwe_profile("He gave up.").mwe_count is None


# --- inputs of the Diagnosis drawer and the comma-gloss necessity gate ---


@pytest.mark.parametrize(
    ("level", "band"),
    [("A1", 0), ("A1+", 0), ("A2", 1), ("A2+", 1), ("B1", 2), ("B1+", 2),
     ("B2", 3), ("B2+", 3), ("C1", 4), ("C1+", 4), ("C2", 5)],
)
def test_a_half_step_level_shares_the_band_of_its_whole_level(level, band):
    from thesis_tool.profiler import level_band

    assert level_band(level) == band


@pytest.mark.parametrize(
    ("word", "target", "gap_at_least_two"),
    [("C1", "A2+", True), ("C2", "B1", True), ("C1", "B1", True),
     ("B2", "B1", False), ("C1", "B2+", False), ("B1", "A2", False)],
)
def test_the_gloss_gate_counts_whole_bands_above_the_target(word, target, gap_at_least_two):
    from thesis_tool.profiler import level_band

    assert (level_band(word) - level_band(target) >= 2) is gap_at_least_two


def test_a_resolved_sense_offers_the_wordnet_gloss_the_drawer_prefills(profiler):
    tokens = profiler.tokens("He walked along the bank of the river and sat down.")
    sense = next(s for t, s in profiler.contextual_senses(tokens) if t.lemma_ == "bank")

    assert sense.definition and sense.label.startswith("NOUN: ")


def test_an_idiom_comes_with_a_gloss_and_pos_for_the_drawer(profiler):
    (give_up,) = [
        m for m in profiler.mwe_profile("We must give up on the plan.").expressions
        if m.phrase == "give up"
    ]

    assert give_up.pos == "VERB" and give_up.definition
    assert give_up.label.startswith("VERB: ")


# --- the adjacent context-explanation check ---


def _cue_after(profiler, text, phrase):
    tokens = profiler.tokens(text)
    (window, *_) = profiler.occurrences(phrase, tokens)
    from thesis_tool.profiler import cue_follows

    return cue_follows(window)


@pytest.mark.parametrize(
    "text",
    [
        "Fans of heavy metal (a loud rock genre) filled the hall.",
        "Fans of heavy metal — a loud rock genre — filled the hall.",
        "Fans love heavy metal, meaning loud rock, all night.",
        "Fans love heavy metal such as old Sabbath albums.",
        "Fans love heavy metal, i.e. loud rock, all night.",
        "Fans love heavy metal e.g. old Sabbath albums.",
    ],
)
def test_a_cue_right_after_the_item_counts_as_an_explanation(profiler, text):
    assert _cue_after(profiler, text, "heavy metal") is True


@pytest.mark.parametrize(
    "text",
    [
        "Unlike tourists who avoid noise (and crowds), heavy metal fans love the noise.",
        "Unlike tourists, heavy metal fans, as a rule, love the noise.",
        "Meaning well, fans love heavy metal every night.",
        "Fans love heavy metal; they also love folk.",
    ],
)
def test_an_earlier_cue_in_the_sentence_does_not_explain_the_item(profiler, text):
    assert _cue_after(profiler, text, "heavy metal") is False


# --- semantic-domain shift and compositionality ---


def test_a_secondary_sense_in_another_domain_is_shifted(profiler):
    bank = sense(profiler, "She deposited money in the bank.", "bank")
    spring = sense(profiler, "The water spring flows from the hill.", "spring")

    assert bank.secondary and bank.lexname != bank.primary_lexname and bank.shifted
    assert spring.shifted and spring.lexname != spring.primary_lexname


def test_a_secondary_sense_in_the_same_domain_is_not_shifted(profiler):
    channel = sense(profiler, "We changed the channels on the television.", "channel")
    assert channel.secondary is True
    assert profiler.sense_of(
        next(t for t in profiler.tokens("The school rules are strict.") if t.lemma_ == "rule")
    ).shifted is False


def test_primary_senses_are_never_shifted(profiler):
    assert sense(profiler, "He sat near the bank of the river.", "bank").shifted is False


def test_literal_compounds_are_not_idioms_but_non_compositional_ones_are(profiler):
    literal = mwes(profiler, "The stone wall, the water level and the root system were old.")
    kept = mwes(profiler, "Fans love heavy metal. It was out of this world. We give up.")

    assert literal == {}
    assert {"heavy metal", "out of this world", "give up"} <= set(kept)


def test_a_typed_literal_compound_is_marked_compositional(profiler):
    tokens = profiler.tokens("The stone wall stood. Fans love heavy metal.")

    assert profiler.keyword_senses("stone wall", tokens)[0].compositional is True
    assert profiler.keyword_senses("heavy metal", tokens)[0].compositional is False


@pytest.mark.skipif(
    profiler_module._corpus("wordnet") is None, reason="WordNet is not installed"
)
def test_clause_scoped_wsd_keeps_the_winding_verb_sense(profiler):
    text = (
        "The road runs where narrow channels wind sharply toward the Black Sea, "
        "a fierce coastal wind blows in winter."
    )
    verb, noun = [t for t in profiler.tokens(text) if t.lower_ == "wind"]

    sense = profiler.sense_of(verb)

    assert "curves" in sense.definition and "scent" not in sense.definition
    assert "air moving" in profiler.sense_of(noun).definition


def test_local_context_stops_at_the_comma(profiler):
    text = "Channels wind sharply toward the sea, a fierce coastal storm blows."
    token = next(t for t in profiler.tokens(text) if t.lower_ == "wind")

    context = profiler_module._local_context(token, set())

    assert "channel" in context and "storm" not in context and "coastal" not in context


def test_semcor_prior_beats_a_weak_overlap_for_a_rare_sense(profiler, monkeypatch):
    class Counted(FakeSynset):
        def __init__(self, count, **kw):
            super().__init__(["thing"], **kw)
            self.tagged = count

        def lemmas(self):
            return [SimpleNamespace(name=lambda: "thing", count=lambda: self.tagged)]

    rare = Counted(0, definition="a quirky idiom")
    core = Counted(40, definition="an everyday object")
    use_corpora(monkeypatch, wordnet=FakeWordNet({("thing", "n"): [rare, core]}))

    chosen = profiler._best_sense(set(), "thing", [rare, core])

    assert chosen is core


# --- Session 2, Part B: words whose spaCy lemma is a different, rarer word ---

DATA = "Researchers collected data on the species of birds in the park."


@pytest.mark.parametrize(
    ("form", "level", "wrong_lemma"),
    [("data", "B2", "datum"), ("species", "B2", "specie")],
)
def test_a_listed_form_is_rated_and_named_as_written(profiler, form, level, wrong_lemma):
    lexical = profiler.diagnose(DATA).lexical
    assert form in lexical.cefr_examples[level]
    assert all(wrong_lemma not in words for words in lexical.cefr_examples.values())


def test_words_above_name_the_form_used(profiler):
    assert profiler.words_above(DATA, "A2") == {"data": "B2", "species": "B2"}


@pytest.mark.parametrize(
    ("sentence", "form", "level"),
    [
        ("The politics of the city changed.", "politics", "B1"),
        ("Children learn mathematics at school.", "mathematics", "B1"),
        ("Many people pay taxes every year.", "taxes", "B1"),
        ("The old man has diabetes.", "diabetes", "B2"),
    ],
)
def test_every_confirmed_form_is_rated_as_written(profiler, sentence, form, level):
    assert form in profiler.diagnose(sentence).lexical.cefr_examples[level]


@pytest.mark.parametrize(
    ("sentence", "lemma", "level"),
    [
        # A correct lemma keeps its rating, even when the form is rarer or commoner.
        ("The statistics were clear.", "statistic", "B1"),
        ("The workers went home.", "worker", "A1"),
        ("The children read books.", "child", "A1"),
    ],
)
def test_unlisted_words_are_still_rated_by_their_lemma(profiler, sentence, lemma, level):
    assert lemma in profiler.diagnose(sentence).lexical.cefr_examples[level]


def test_form_rated_words_are_a_short_documented_list():
    assert profiler_module.FORM_RATED == {
        "data", "diabetes", "mathematics", "politics", "relies", "species", "taxes",
    }  # fmt: skip
