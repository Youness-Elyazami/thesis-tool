"""Step 1 clean-up of text copied from PDFs: visible, undoable, never silent guesses."""

import json

import pytest

from thesis_tool.text_repairs import repair_text


def repaired(text: str, flips=()) -> str:
    return repair_text(text, flips)[0]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("The ﬁrst study", "The first study"),
        ("a ﬂat ﬁeld", "a flat field"),
        ("an eﬀect", "an effect"),
        ("an oﬃce", "an office"),
        ("a baﬄing result", "a baffling result"),
    ],
)
def test_ligature_characters_are_spelled_out(before, after):
    assert repaired(before) == after


def test_invisible_control_characters_are_removed():
    text = "in\u00adfluence and\u200b data\u0007 here\ufeff"
    assert repaired(text) == "influence and data here"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("the in¯uence of age", "the influence of age"),
        ("the ¯ow of input", "the flow of input"),
        ("a scienti®c claim", "a scientific claim"),
        ("the ®rst week", "the first week"),
        ("a clear de®nition", "a clear definition"),
        ("Scienti®c work", "Scientific work"),
    ],
)
def test_broken_fi_and_fl_symbols_are_repaired(before, after):
    assert repaired(before) == after


@pytest.mark.parametrize(
    "text",
    [
        "She ate a McMuffin® for breakfast.",
        "Children build with LEGO® bricks.",
        "The café served crème brûlée in Montréal.",
        "Le français reste une langue importante.",
        "Youness and Zoë met Mr Ó Briain in Rabat.",
        "Input – not output — matters, as in 1990–2000.",
        "Learners sat a pre- and post-test.",
        "first- or second-year students",
        "a well-known co-operation",
        "the ® symbol and ¯ alone",
        "a¯ ®",
    ],
)
def test_text_that_must_not_change(text):
    assert repair_text(text) == (text, [])


def test_split_hyphen_is_joined_but_keeps_its_hyphen_when_that_is_the_word():
    assert repaired("a non- ideological text") == "a non-ideological text"


def test_line_break_hyphen_is_closed_when_the_closed_word_is_commoner():
    assert repaired("an inter- national study") == "an international study"


def test_lost_letters_are_suggested_but_never_applied_silently():
    text, repairs = repair_text("Individual dierences matter.")
    assert text == "Individual dierences matter."
    assert [(r.kind, r.before, r.after, r.applied) for r in repairs] == [
        ("lost_letters", "dierences", "differences", False)
    ]


def test_accepting_a_suggestion_applies_it():
    text, repairs = repair_text("Individual dierences matter.", flips=[0])
    assert text == "Individual differences matter."
    assert repairs[0].applied


def test_each_repair_can_be_undone_on_its_own():
    source = "The ﬁrst in¯uence on the ﬁrst ¯ow."
    text, repairs = repair_text(source)
    assert text == "The first influence on the first flow."
    labels = [(r.before, r.after, r.count) for r in repairs]
    assert labels == [("ﬁrst", "first", 2), ("in¯uence", "influence", 1), ("¯ow", "flow", 1)]
    undone, repairs = repair_text(source, flips=[1])
    assert undone == "The first in¯uence on the first flow."
    assert [r.applied for r in repairs] == [True, False, True]


def test_unknown_flips_are_ignored():
    assert repaired("The ﬁrst day", flips=[7, -1]) == "The first day"


def test_record_lists_every_item_without_offsets():
    _, repairs = repair_text("Individual dierences and the ﬁrst\u00ad case.")
    record = json.loads(json.dumps([r.record() for r in repairs]))
    assert record == [
        {"kind": "lost_letters", "before": "dierences", "after": "differences",
         "count": 1, "applied": False},
        {"kind": "ligature", "before": "ﬁrst", "after": "first", "count": 1,
         "applied": True},
        {"kind": "invisible", "before": "U+00AD SOFT HYPHEN", "after": "", "count": 1,
         "applied": True},
    ]


def test_the_100_stress_passages_need_no_repair():
    from pathlib import Path

    corpus = Path(__file__).resolve().parents[1] / "benchmarks/data/b2_stress_100.json"
    passages = json.loads(corpus.read_text(encoding="utf-8"))["passages"]
    assert all(repair_text(p["source_text"])[1] == [] for p in passages)
