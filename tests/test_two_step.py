"""Rehaul Stage 1b (under test): source -> common base with easier words -> A2 and
A2+ versions, one model call per paragraph. Invented texts only."""

import json
import re
from pathlib import Path

import pytest
from fakes import FakeOllama

from thesis_tool.adapter import Adapter, call_limit, num_predict
from thesis_tool.profiler import get_profiler
from thesis_tool.two_step import (
    BASE_ATTEMPTS,
    VERSION_LEVELS,
    TwoStep,
    base_prompt,
    found_words,
    version_prompt,
)

SOURCE = (
    "In 2019 the engineer Maria Lopez inspected 12 bridges in the region. "
    "She documented every crack with great precision.\n\n"
    "The council postponed the repairs because the budget was insufficient. "
    "Residents were not informed about the delay."
)
TARGETS = ("bridges", "budget")
KEEP = ("engineer", "residents")
PARA_1 = SOURCE.split("\n\n")[0]
PARA_2 = SOURCE.split("\n\n")[1]
EASY_1 = (
    "In 2019 the engineer Maria Lopez looked at 12 bridges in the area. "
    "She wrote down every crack with great care."
)
EASY_2 = (
    "The council moved the repairs to a later date because the budget was too small. "
    "Residents were not told about the delay."
)


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


def make(profiler, *replies):
    client = FakeOllama(*replies)
    return TwoStep(Adapter(profiler, client), "qwen3.5:9b"), client


def message(client, index):
    return client.calls[index]["messages"][-1]["content"]


# --- the prompts ---


def test_the_base_prompt_asks_for_easier_words_only_and_names_the_kept_words():
    prompt = base_prompt(PARA_1, ["bridges", "engineer"])
    for line in (
        "Replace hard words with easier words for an A2 learner.",
        "Keep every fact, example, reason and number, in the same order. Add nothing.",
        "Keep these words exactly: bridges, engineer.",
        "Replace a hard word only with an easier word or short phrase that means the "
        "same. If there is none, keep the hard word.",
        "Never replace a specific word with a general one such as place, thing, stuff, "
        "way or bad.",
    ):
        assert line in prompt
    assert f"<source>{PARA_1}</source>" in prompt
    assert not re.search(r"short(er)? sentence|split|explain|definition", prompt, re.I)


def test_the_base_prompt_leaves_out_the_keep_line_when_no_word_is_kept():
    assert "Keep these words exactly" not in base_prompt(PARA_1, [])


def test_the_a2_and_a2_plus_prompts_follow_the_design():
    a2 = version_prompt(EASY_1, "A2", ["bridges"])
    assert "Use the same words as the text." in a2
    assert "One idea per sentence, about 8 to 10 words." in a2
    assert "So, But, Because of this, Then or Also" in a2
    assert "Leave nothing out and add nothing." in a2
    plus = version_prompt(EASY_1, "A2+", ["bridges"])
    assert "Use the same words as the text." in plus
    assert "because, so, if, when, who or that" in plus
    assert "No sentence over 20 words." in plus
    assert "Leave nothing out and add nothing." in plus
    for prompt in (a2, plus):
        assert "Keep these words exactly: bridges." in prompt
        assert f"<source>{EASY_1}</source>" in prompt
        assert not re.search(r"explain|definition|paraphrase", prompt, re.I)
    assert set(VERSION_LEVELS) == {"A2", "A2+"}


def test_keep_and_target_words_are_matched_by_lemma_in_each_paragraph(profiler):
    assert found_words(profiler, PARA_1, ["bridge", "engineer", "residents"]) == [
        "bridge", "engineer",
    ]  # fmt: skip
    assert found_words(profiler, PARA_2, ["resident", "budget"]) == ["resident", "budget"]


# --- the base ---


def test_the_base_makes_one_call_per_paragraph_and_keeps_the_source_breaks(
    profiler, monkeypatch
):
    two, client = make(profiler, {"adapted_text": EASY_1}, {"adapted_text": EASY_2})
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert len(client.calls) == 2
    assert base["text"] == f"{EASY_1}\n\n{EASY_2}"
    assert [p["chosen"] for p in base["paragraphs"]] == [1, 1]
    assert PARA_1 in message(client, 0) and PARA_2 not in message(client, 0)
    assert PARA_2 in message(client, 1) and PARA_1 not in message(client, 1)
    # Each paragraph names only the target and KEEP words it contains.
    assert "Keep these words exactly: bridges, engineer." in message(client, 0)
    assert "Keep these words exactly: budget, residents." in message(client, 1)


def test_a_blank_line_inside_a_reply_cannot_move_text_to_another_paragraph(
    profiler, monkeypatch
):
    two, _ = make(
        profiler,
        {"adapted_text": "In 2019 the engineer Maria Lopez looked at 12 bridges.\n\nShe wrote."},
        {"adapted_text": EASY_2},
    )
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert base["text"].count("\n\n") == 1
    first = "In 2019 the engineer Maria Lopez looked at 12 bridges. She wrote."
    assert base["text"].startswith(first)


def test_hard_words_left_bring_a_second_attempt_with_the_draft_and_no_keep_rest(
    profiler, monkeypatch
):
    hard = {EASY_1: {"inspect": "B2"}, "fixed": {}}
    two, client = make(
        profiler,
        {"adapted_text": EASY_1}, {"adapted_text": "fixed"}, {"adapted_text": EASY_2},
    )  # fmt: skip
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: hard.get(text, {}))
    monkeypatch.setattr(TwoStep, "missing", lambda self, source, text, kept: [])
    base = two.base(SOURCE, TARGETS, KEEP)
    assert len(client.calls) == 3
    retry = client.calls[1]["messages"]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert json.loads(retry[2]["content"]) == {"adapted_text": EASY_1}
    assert "inspect" in retry[3]["content"]
    assert "change only what is listed" not in retry[3]["content"].casefold()
    assert base["paragraphs"][0]["chosen"] == 2
    assert base["text"].startswith("fixed")


def test_the_second_attempt_quotes_the_original_wording_of_each_missing_item(
    profiler, monkeypatch
):
    lost = "In the region an engineer looked at bridges. She wrote down every crack."
    two, client = make(
        profiler, {"adapted_text": lost}, {"adapted_text": EASY_1}, {"adapted_text": EASY_2}
    )
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    two.base(SOURCE, TARGETS, KEEP)
    correction = message(client, 1)
    for item in ("2019", "12", "Maria Lopez"):
        assert item in correction
    assert "In 2019 the engineer Maria Lopez inspected 12 bridges in the region." in correction


def test_the_attempt_with_fewer_missing_items_wins_then_fewer_hard_words(
    profiler, monkeypatch
):
    worse = "In 2019 the engineer looked at bridges. She wrote down every crack."
    two, _ = make(
        profiler, {"adapted_text": EASY_1}, {"adapted_text": worse}, {"adapted_text": EASY_2}
    )
    hard = {EASY_1: {"precision": "B2"}}
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: hard.get(text, {}))
    base = two.base(SOURCE, TARGETS, KEEP)
    first = base["paragraphs"][0]
    assert len(first["attempts"]) == BASE_ATTEMPTS == 2
    assert first["attempts"][1]["missing"]  # the second lost Maria Lopez and 12
    assert first["chosen"] == 1


def test_an_equal_second_attempt_does_not_replace_the_first(profiler, monkeypatch):
    two, _ = make(
        profiler, {"adapted_text": EASY_1}, {"adapted_text": EASY_1}, {"adapted_text": EASY_2}
    )
    monkeypatch.setattr(
        TwoStep, "hard_words",
        lambda self, text, source, kept: {"precision": "B2"} if text == EASY_1 else {},
    )  # fmt: skip
    base = two.base(SOURCE, TARGETS, KEEP)
    assert base["paragraphs"][0]["chosen"] == 1


def test_never_more_than_two_base_calls_per_paragraph(profiler, monkeypatch):
    two, client = make(profiler, *[{"adapted_text": "x y z."}] * 4)
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {"zzz": "C1"})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert len(client.calls) == 4
    assert all(len(p["attempts"]) == 2 for p in base["paragraphs"])


def test_an_invalid_first_reply_gets_a_fresh_second_request(profiler, monkeypatch):
    two, client = make(profiler, "not json", {"adapted_text": EASY_1}, {"adapted_text": EASY_2})
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert [m["role"] for m in client.calls[1]["messages"]] == ["system", "user"]
    assert "not valid JSON" in message(client, 1)
    assert base["paragraphs"][0]["attempts"][0]["invalid"] is True
    assert base["paragraphs"][0]["chosen"] == 2


def test_a_timed_out_call_uses_up_its_attempt(profiler, monkeypatch):
    two, client = make(
        profiler, TimeoutError("late"), {"adapted_text": EASY_1}, {"adapted_text": EASY_2}
    )
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert base["paragraphs"][0]["attempts"][0]["timed_out"] is True
    assert [m["role"] for m in client.calls[1]["messages"]] == ["system", "user"]
    assert base["paragraphs"][0]["chosen"] == 2


def test_a_paragraph_with_no_usable_reply_keeps_its_source_and_is_flagged(
    profiler, monkeypatch
):
    two, _ = make(profiler, "bad", "bad", {"adapted_text": EASY_2})
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    assert base["paragraphs"][0]["chosen"] is None
    assert base["paragraphs"][0]["text"] == PARA_1
    assert base["failed_paragraphs"] == 1


def test_each_call_has_the_stage_0_time_limit(profiler, monkeypatch):
    two, client = make(profiler, {"adapted_text": EASY_1}, {"adapted_text": EASY_2})
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    base = two.base(SOURCE, TARGETS, KEEP)
    call = base["paragraphs"][0]["attempts"][0]["calls"][0]
    words = len(PARA_1.split())
    assert call["num_predict"] == num_predict(words)
    assert call["limit_s"] == round(call_limit(num_predict(words)), 1)
    assert client.calls[0]["options"]["temperature"] == 0.15
    assert client.calls[0]["options"]["seed"] == 42


# --- the versions ---


@pytest.mark.parametrize("level", ["A2", "A2+"])
def test_a_version_is_one_call_per_base_paragraph_and_never_retried(profiler, level):
    base = f"{EASY_1}\n\n{EASY_2}"
    two, client = make(profiler, {"adapted_text": "One."}, {"adapted_text": "Two."})
    version = two.version(base, level, TARGETS, KEEP)
    assert len(client.calls) == 2
    assert version["text"] == "One.\n\nTwo."
    assert all(len(p["attempts"]) == 1 for p in version["paragraphs"])
    assert version["level"] == level


def test_a_failed_version_call_keeps_the_base_paragraph_and_is_flagged(profiler):
    base = f"{EASY_1}\n\n{EASY_2}"
    two, client = make(profiler, "bad", {"adapted_text": "Two."})
    version = two.version(base, "A2", TARGETS, KEEP)
    assert len(client.calls) == 2
    assert version["text"] == f"{EASY_1}\n\nTwo."
    assert version["failed_paragraphs"] == 1


def test_the_versions_protect_the_words_their_base_paragraph_has(profiler):
    base = f"{EASY_1}\n\n{EASY_2}"
    two, client = make(profiler, {"adapted_text": "One."}, {"adapted_text": "Two."})
    two.version(base, "A2+", TARGETS, KEEP)
    assert "Keep these words exactly: bridges, engineer." in message(client, 0)
    assert "Keep these words exactly: budget, residents." in message(client, 1)


def test_stat_itself_never_imports_the_two_step_pipeline():
    src = Path(__file__).resolve().parents[1] / "src" / "thesis_tool"
    users = [p.name for p in src.glob("*.py") if p.name != "two_step.py"
             and "two_step" in p.read_text(encoding="utf-8")]  # fmt: skip
    assert users == []


# --- the runner script ---


def test_the_runner_makes_both_versions_from_the_same_saved_base(
    profiler, monkeypatch, tmp_path
):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_two_step

    client = FakeOllama(
        {"adapted_text": EASY_1}, {"adapted_text": EASY_2},  # the base
        {"adapted_text": "A2 one."}, {"adapted_text": "A2 two."},
        {"adapted_text": "A2+ one."}, {"adapted_text": "A2+ two."},
    )  # fmt: skip
    monkeypatch.setattr(run_two_step, "chat_client", lambda url: client)
    monkeypatch.setattr(run_two_step, "get_profiler", lambda: profiler)
    monkeypatch.setattr(run_two_step, "commit", lambda: "abc1234")
    monkeypatch.setattr(TwoStep, "hard_words", lambda self, text, source, kept: {})
    passages = tmp_path / "passages.json"
    passages.write_text(json.dumps({"passages": [{
        "id": "INVENTED-1", "group": "easier", "discipline": "", "source_text": SOURCE,
        "target_keywords": list(TARGETS), "keep_words": list(KEEP),
    }]}), encoding="utf-8")  # fmt: skip
    base_dir, a2, plus = tmp_path / "base", tmp_path / "a2", tmp_path / "a2plus"
    assert run_two_step.main(["base", "--passages", str(passages), "--out-dir", str(base_dir)]) == 0
    for level, folder in (("A2", a2), ("A2+", plus)):
        assert run_two_step.main([
            "version", "--level", level, "--base-dir", str(base_dir), "--out-dir", str(folder)
        ]) == 0  # fmt: skip
    base = run_two_step.read_jsonl(base_dir / "results.jsonl")[0]
    for folder, text in ((a2, "A2 one.\n\nA2 two."), (plus, "A2+ one.\n\nA2+ two.")):
        row = run_two_step.read_jsonl(folder / "results.jsonl")[0]
        assert row["base_text"] == base["text"] == f"{EASY_1}\n\n{EASY_2}"
        assert row["text"] == text
        assert row["keep_words"] == list(KEEP)
    assert EASY_1 in message(client, 2) and EASY_1 in message(client, 4)
    audit = json.loads((plus / "stress_full_audit.json").read_text(encoding="utf-8"))
    assert audit["settings"]["step"] == "A2+" and audit["results"] == ["INVENTED-1"]
    with pytest.raises(FileExistsError):
        run_two_step.main(["base", "--passages", str(passages), "--out-dir", str(base_dir)])
