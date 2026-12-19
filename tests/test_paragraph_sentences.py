"""Rehaul Stage 0 Part B: sentences split by paragraph; no unrequested explanation."""

import re

import pytest

from fakes import FakeOllama
from thesis_tool.adapter import Adapter, ItemTreatment
from thesis_tool.profiler import get_profiler
from test_adapter import DROPPED, GLOSSED_REWRITE, RECOVERED, REWRITE, SOURCE, reply, run

# spaCy joins a heading without a full stop to the next paragraph's first sentence.
HEADED = (
    "Careful Work\n\n"
    "Most shoppers never think about where their clothes come from. They buy "
    "cheap shirts without asking who made them."
)


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


@pytest.fixture(scope="module")
def adapter(profiler):
    return Adapter(profiler, FakeOllama())


# --- Part B.1: sentences are found inside each paragraph ---


def test_no_sentence_crosses_a_paragraph_break(adapter, profiler):
    joined = [s.text for s in profiler.parse(HEADED).sents]
    assert any("\n" in s for s in joined)  # the bug this guards against

    found = [s.text.strip() for s in adapter._sentences(HEADED)]

    assert found == [
        "Careful Work",
        "Most shoppers never think about where their clothes come from.",
        "They buy cheap shirts without asking who made them.",
    ]
    assert not any("\n" in s for s in found)


def test_alignment_pairs_never_hold_a_paragraph_break(adapter):
    adapted = HEADED.replace("cheap shirts", "low-cost shirts")

    pairs = adapter.alignment(HEADED, adapted)

    assert [p.source for p in pairs][:2] == [
        "Careful Work",
        "Most shoppers never think about where their clothes come from.",
    ]
    assert not any("\n" in (p.source or "") + "".join(p.rewrite) for p in pairs)


def test_a_sentence_repair_after_a_heading_sends_only_its_own_sentence(profiler):
    text = f"Careful Work\n\n{SOURCE}"

    result, client = run(
        profiler, [reply(text), reply(f"Careful Work\n\n{DROPPED}"),
                   reply(REWRITE)],
        text=text, keywords=["meticulous"],
    )  # fmt: skip

    assert f"<sentence>{DROPPED}</sentence>" in client.prompt(2)
    assert result.adapted_text == f"Careful Work\n\n{REWRITE}"


# --- Part B.2: no request for an explanation unless one was asked for ---

# Wording that asks the model to write a definition or explanation. Wording that
# forbids one ("add no explanation", "with no explanation") is allowed.
AFFIRMATIVE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwrite (?:the |a )?(?:actual |real )?(?:definition|explanation)",
        r"\bwrite a 3-6 word explanation",
        r"\bexplain (?:it|each|them) in",
        r"\bfollowed (?:immediately |directly )?by (?:a |an )?(?:brief )?"
        r"(?:explanation|definition)",
        r"\binsert a natural appositive definition",
        r"\badd a comma, \d+ to \d+ simple",
        r"\bdefinition between commas",
    )
]


def affirmative(prompt: str) -> list[str]:
    return [m.group() for p in AFFIRMATIVE for m in p.finditer(prompt)]


def every_prompt(client) -> list[str]:
    return [client.prompt(i) for i in range(len(client.calls))]


def test_the_affirmative_patterns_do_match_when_an_explanation_is_requested(profiler):
    _, client = run(
        profiler, [reply(GLOSSED_REWRITE)] * 3, level="B1",
        treatments=[ItemTreatment(item="plausible", treatment="comma")],
    )  # fmt: skip

    assert affirmative(client.prompt(0))


def test_a_leak_retry_without_a_requested_explanation_asks_for_none(profiler):
    leaked = REWRITE.replace("truly awful", "in your own words")

    _, client = run(profiler, [reply(leaked), reply(REWRITE)], level="B1")

    retry = client.prompt(1).splitlines()[-1]
    assert "instruction text" in retry
    assert "remove" in retry and "add no explanation" in retry
    assert not affirmative(retry)


def test_a_leak_retry_with_a_requested_explanation_still_asks_for_it(profiler):
    leaked = GLOSSED_REWRITE.replace("easy to believe", "a brief 3-6 word explanation")

    _, client = run(
        profiler, [reply(leaked), reply(GLOSSED_REWRITE)], level="B1",
        treatments=[ItemTreatment(item="plausible", treatment="comma")],
    )  # fmt: skip

    assert "actual definition between commas" in client.prompt(1)


def test_with_explanations_off_no_prompt_or_retry_asks_for_one(profiler):
    """Every branch reachable without a requested explanation: an invalid reply, a
    leak, lost keywords (restore feedback), the sentence-repair attempt, a copy."""
    leaked = REWRITE.replace("truly awful", "in your own words")
    prompts = []
    for replies in (
        ["not json", reply(REWRITE)],
        [reply(leaked), reply(DROPPED), reply(RECOVERED)],  # leak, keywords, repair
        [reply(DROPPED), reply(DROPPED), reply(RECOVERED)],
        [reply(SOURCE), reply(REWRITE)],  # copy
    ):
        # Spare replies: repairs and retries may ask more than the branch needs.
        spare = [reply(RECOVERED)] * 6
        _, client = run(profiler, replies + spare, level="B1", keywords=["meticulous"])
        prompts += every_prompt(client)

    assert len(prompts) >= 8
    assert any("<sentence>" in p for p in prompts)  # the repair branch was reached
    assert [found for p in prompts if (found := affirmative(p))] == []


def test_too_long_repair_advice_names_no_explanation_for_a_plain_keyword(profiler):
    from thesis_tool.adapter import KeywordReport, _repair_advice

    plain = KeywordReport(keyword="meticulous", lemma="meticulous", cefr_level="C2",
                          in_source=True, glossed=False, survived=None)  # fmt: skip
    glossed = plain.model_copy(update={"glossed": True})

    assert "explanation" not in _repair_advice("too long", [(plain, "meticulous", "")])
    assert "explanation" in _repair_advice("too long", [(glossed, "meticulous", "")])
