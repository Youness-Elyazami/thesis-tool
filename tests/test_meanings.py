"""Which word meanings reach the rewriting model (Session 1, 18 December 2026).

STAT's automatic WordNet guesses were sent to the model as if they were facts:
"instruction" as "profession of a teacher", "fall" in "rise and fall" as the season,
"run" in "in the long run" as a score in baseball. Only a meaning the researcher
confirmed may now reach the model, in the first prompt or in any retry. Every
sentence here is invented for the test.
"""

import re

import pytest

from fakes import FakeOllama
from thesis_tool.adapter import Adapter, ItemTreatment, _definition_copies
from thesis_tool.profiler import get_profiler

RISE_AND_FALL = "The study traces the rise and fall of small towns."
BANK_ON = "Teachers bank on experience in the long run."
RIVER = "They walked along the river bank and fished from the muddy bank all day long."
DRIFTED = "They went to the bank to ask for a loan and deposit money all day long."
LOAN = (
    "The bank approved the loan and the money was deposited into the account "
    "by the local farmers on a Monday morning."
)


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


def reply(text: str) -> dict:
    return {"adapted_text": text}


def adapt(profiler, replies, text, keywords=(), treatments=(), level="A2"):
    client = FakeOllama(*replies)
    result = Adapter(profiler, client).adapt(
        text, level, True, list(keywords), "experimental_i_plus_1",
        treatments=list(treatments),
    )  # fmt: skip
    return result, client


def prompts(client) -> list[str]:
    """What the model was sent on every call: the first prompt and each retry."""
    return [call["messages"][1]["content"] for call in client.calls]


def line(prompt: str, label: str) -> str:
    return next((x for x in prompt.splitlines() if x.startswith(f"{label}:")), "")


def automatic_definition(profiler, keyword: str, text: str) -> str:
    (sense, *_) = profiler.keyword_senses(keyword, profiler.tokens(text))
    return sense.definition


# --- no automatic background senses ---


def test_rise_and_fall_sends_no_season_meaning(profiler):
    _, client = adapt(profiler, [reply(RISE_AND_FALL)] * 2, RISE_AND_FALL)

    for prompt in prompts(client):
        assert "season" not in prompt and "leaves" not in prompt
        assert "contextual words" not in prompt


@pytest.mark.parametrize("keywords", [(), ("bank",)])
def test_bank_on_in_the_long_run_sends_no_sense_for_bank_or_run(profiler, keywords):
    _, client = adapt(profiler, [reply(BANK_ON)] * 2, BANK_ON, keywords)

    for prompt in prompts(client):
        assert "baseball" not in prompt and "laterally" not in prompt
        assert not re.search(r"\b(bank|run) \(", prompt)
        assert "KEYWORD SENSES" not in prompt


# --- keyword senses only when the researcher confirmed them ---


def test_an_unconfirmed_keyword_sense_never_reaches_the_model(profiler):
    sense = automatic_definition(profiler, "bank", RIVER)
    result, client = adapt(
        profiler, [reply(DRIFTED), reply(RIVER)], RIVER, ["bank"], level="B1"
    )

    assert len(client.calls) == 2  # the drift retry happened
    for prompt in prompts(client):
        assert sense not in prompt
        assert "sloping land" not in prompt and "financial institution" not in prompt
    assert result.keywords[0].sense is not None  # still shown to the researcher
    assert result.keywords[0].meaning is None


def test_an_unconfirmed_drawer_meaning_is_not_sent(profiler):
    sense = automatic_definition(profiler, "bank", RIVER)
    _, client = adapt(
        profiler, [reply(RIVER)] * 2, RIVER, ["bank"],
        [ItemTreatment(item="bank", treatment="keep", meaning=sense)], level="B1",
    )  # fmt: skip

    assert sense not in prompts(client)[0]


@pytest.mark.parametrize(
    "meaning", ["the side of a river where people fish", None]
)  # None: the automatic guess itself, confirmed with the button
def test_a_confirmed_meaning_reaches_the_model_word_for_word(profiler, meaning):
    meaning = meaning or automatic_definition(profiler, "bank", RIVER)
    result, client = adapt(
        profiler, [reply(RIVER)] * 2, RIVER, ["bank"],
        [ItemTreatment(item="bank", treatment="keep", meaning=meaning, confirmed=True)],
        level="B1",
    )  # fmt: skip

    assert f"bank ({meaning})" in line(prompts(client)[0], "KEYWORD SENSES")
    assert result.keywords[0].meaning == meaning


def test_explain_in_commas_confirms_the_meaning_shown(profiler):
    meaning = "a person who teaches"
    text = "The instructor explained the plan to the students in the morning."
    _, client = adapt(
        profiler, [reply(text)] * 2, text, [],
        [ItemTreatment(item="instructor", treatment="comma", meaning=meaning)],
    )  # fmt: skip

    assert f"instructor ({meaning})" in line(prompts(client)[0], "KEYWORD SENSES")


def test_sense_drift_feedback_quotes_only_a_confirmed_meaning(profiler):
    sense = automatic_definition(profiler, "bank", RIVER)
    _, client = adapt(
        profiler, [reply(DRIFTED), reply(RIVER)], RIVER, ["bank"],
        [ItemTreatment(item="bank", treatment="keep", meaning=sense, confirmed=True)],
        level="B1",
    )  # fmt: skip

    retry = prompts(client)[1].rpartition("Correct your previous rewrite:")[2]
    assert "sense drift" in retry and sense in retry
    assert "financial institution" not in retry  # the drifted guess is never quoted


def test_a_dropped_keyword_is_restored_without_an_unconfirmed_meaning(profiler):
    sense = automatic_definition(profiler, "bank", RIVER)
    lost = "They walked along the river and fished from the muddy side all day long."
    _, client = adapt(profiler, [reply(lost), reply(RIVER)], RIVER, ["bank"], level="B1")

    assert 'restore "bank"' in prompts(client)[1]
    assert all(sense not in prompt for prompt in prompts(client))


# --- idioms by name only; transparent compounds left out ---


def test_idioms_are_listed_by_name_without_a_definition(profiler):
    _, client = adapt(profiler, [reply(BANK_ON)] * 2, BANK_ON)

    listed = line(prompts(client)[0], "IDIOMS AND PHRASAL VERBS")
    assert "in the long run" in listed
    assert "(" not in listed and "lengthy period" not in listed


def test_a_transparent_noun_compound_is_not_in_the_paraphrase_list(profiler):
    text = "Many children go to a public school near home, but some give up early."
    found = {m.phrase for m in profiler.mwe_profile(text).expressions}
    assert {"public school", "give up"} <= found  # both are detected and measured

    _, client = adapt(profiler, [reply(text)] * 2, text)

    listed = line(prompts(client)[0], "IDIOMS AND PHRASAL VERBS")
    assert "give up" in listed and "public school" not in listed


# --- copied definition wording anywhere in the text ---


def test_copied_definition_wording_is_found_outside_commas():
    found = _definition_copies(
        "We need to explain the rules to the class.",
        "We need to make free from confusion the rules for the class.",
        ["make free from confusion or ambiguity; make clear"],
    )
    assert found == ["make free from confusion"]


@pytest.mark.parametrize(
    ("source", "adapted", "why"),
    [
        ("The plan is in the order of things.", "It is in the order of the day.",
         "only one content word"),
        ("We make free from confusion the rules.", "We make free from confusion the plan.",
         "already in the source"),
        ("The rules were clear.", "The rules were free from mistakes.",
         "three words only"),
    ],
)  # fmt: skip
def test_ordinary_phrases_are_not_definition_copies(source, adapted, why):
    definitions = ["the act of putting it in the order of things",
                   "make free from confusion or ambiguity; make clear"]  # fmt: skip
    assert _definition_copies(source, adapted, definitions) == [], why


def test_a_rewrite_copying_a_keyword_definition_is_retried_and_warned(profiler):
    definition = automatic_definition(profiler, "bank", LOAN)
    copied = (
        "The bank accepts deposits and channels the money into loans. It gave the "
        "loan to the local farmers on a Monday morning."
    )
    assert "accepts deposits and channels" in definition

    result, client = adapt(profiler, [reply(copied)] * 2, LOAN, ["bank"], level="B1")

    assert "dictionary" in result.attempt_log[0]["failed_checks"]
    assert len(client.calls) == 2
    assert "accepts deposits" not in prompts(client)[1].rpartition("Correct")[2]
    assert any("accepts deposits and channels" in w for w in result.warnings)


def test_an_ordinary_rewrite_is_not_flagged_as_a_definition_copy(profiler):
    plain = (
        "The bank said yes to the loan, and the local farmers put the money into "
        "the account on a Monday morning."
    )
    result, _ = adapt(profiler, [reply(plain)] * 2, LOAN, ["bank"], level="B1")

    assert all("dictionary" not in e["failed_checks"] for e in result.attempt_log)
