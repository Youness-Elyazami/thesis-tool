"""Rehaul Stage 1: experiment switches (Part A) and the changes under test (Part B)."""

import json
import re
import sys
from pathlib import Path

import pytest
from fakes import FakeOllama
from golden_scenarios import SCENARIOS, run_scenario

from thesis_tool.adapter import Adapter
from thesis_tool.experiments import VERSIONS, Experiments
from thesis_tool.profiler import get_profiler

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "e0_prompts.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def profiler():
    return get_profiler()


# --- Part A: switches, all off by default ---


def test_the_golden_copy_was_made_at_c78311c_for_every_scenario():
    assert GOLDEN["commit"] == "c78311c"
    assert set(GOLDEN["scenarios"]) == set(SCENARIOS)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_with_every_switch_off_prompts_retries_rankings_and_results_match_c78311c(
    profiler, name
):
    expected = GOLDEN["scenarios"][name]
    for options in ({}, {"experiments": Experiments()}):
        got = json.loads(json.dumps(run_scenario(profiler, name, **options)))
        assert got["calls"] == expected["calls"]
        assert got["result"] == expected["result"]


def test_every_switch_is_off_by_default():
    assert Experiments() == VERSIONS["E0"]
    assert not any(Experiments().switches().values())
    assert set(Experiments().switches()) == {"draft", "paragraphs", "third_pass", "copy_rule"}


def test_the_versions_turn_on_exactly_their_switches():
    on = {name: sorted(k for k, v in e.switches().items() if v) for name, e in VERSIONS.items()}
    assert on == {
        "E0": [],
        "E1": ["draft"],
        "E1b": ["draft", "third_pass"],
        "E2": ["paragraphs"],
        "E4": ["copy_rule"],
        "ALL": ["copy_rule", "draft", "paragraphs", "third_pass"],
    }


def test_the_third_pass_needs_the_draft_conversation():
    with pytest.raises(ValueError):
        Experiments(third_pass=True)


def test_the_stat_screen_uses_no_switch(profiler, tmp_path):
    from fastapi.testclient import TestClient

    from thesis_tool.app import create_app

    app = create_app(profiler, FakeOllama(), tmp_path / "study.db")
    with TestClient(app) as client:
        assert app.state.adapter.experiments == Experiments()
        page = client.get("/").text
    assert not re.search(r"third_pass|copy_rule|--switch|E1b", page)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stress


def stress_run(monkeypatch, tmp_path, *extra):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"passages": [{"id": "P01"}]}), encoding="utf-8")
    made = {}

    def adapter(*args, **kwargs):
        made.update(kwargs)
        return Adapter(get_profiler(), FakeOllama(), **kwargs)

    def run_passage(_profiler, _adapter, passage, _settings):
        row = {"source_level": "B2", "adapted_level": "A2", "missing_keywords": "[]",
               "elapsed_ms": 1}  # fmt: skip
        return {
            "id": passage["id"], "summary_row": row, "source_text": "A lake.",
            "adapted_text": "A lake.", "adaptation": {"measures": {}},
            "keyword_verification": {"attempt_log": []},
        }  # fmt: skip

    monkeypatch.setattr(run_stress, "run_passage", run_passage)
    monkeypatch.setattr(run_stress, "Adapter", adapter)
    monkeypatch.setattr(run_stress, "chat_client", lambda _url: None)
    monkeypatch.setattr(run_stress, "commit", lambda: "abc1234")
    out = tmp_path / "out"
    assert run_stress.main(["--corpus", str(corpus), "--out-dir", str(out), *extra]) == 0
    audit = json.loads((out / run_stress.AUDIT_NAME).read_text(encoding="utf-8"))
    return audit, made


def test_run_stress_turns_switches_on_and_records_them(monkeypatch, tmp_path):
    audit, made = stress_run(monkeypatch, tmp_path, "--switch", "draft", "--switch", "copy_rule")
    assert made["experiments"] == Experiments(draft=True, copy_rule=True)
    assert audit["settings"]["switches"] == {
        "draft": True, "paragraphs": False, "third_pass": False, "copy_rule": True
    }
    assert audit["results"][0]["settings"]["switches"]["draft"] is True


def test_run_stress_turns_a_version_on_by_name(monkeypatch, tmp_path):
    audit, made = stress_run(monkeypatch, tmp_path, "--version", "E1b")
    assert made["experiments"] == VERSIONS["E1b"]
    assert audit["settings"]["version"] == "E1b"


def test_run_stress_without_switches_records_them_all_off(monkeypatch, tmp_path):
    audit, made = stress_run(monkeypatch, tmp_path)
    assert made["experiments"] == Experiments()
    assert not any(audit["settings"]["switches"].values())


def test_run_info_records_the_switches(tmp_path, monkeypatch):
    import run_info

    folder = tmp_path / "run"
    folder.mkdir()
    settings = {"model": "qwen3.5:9b", "commit": "abc1234",
                "switches": Experiments(draft=True).switches(), "version": "E1"}  # fmt: skip
    (folder / "stress_full_audit.json").write_text(
        json.dumps({"settings": settings, "results": [], "failures": {}}), encoding="utf-8"
    )
    monkeypatch.setattr(run_info, "_get", lambda path: {
        "/api/tags": {"models": [{"name": "qwen3.5:9b", "digest": "d"}]},
        "/api/version": {"version": "0.0"},
    }[path])  # fmt: skip
    monkeypatch.setattr(run_info, "_run", lambda *command: "")

    assert run_info.main([str(folder)]) == 0

    info = json.loads((folder / "RUN_INFO.json").read_text(encoding="utf-8"))
    assert info["switches"] == Experiments(draft=True).switches()
    assert info["version"] == "E1"
    assert info["server"] == "local" and info["operating_system"] == "Windows 11"


# --- Part B: the changes under test ---

from test_adapter import DROPPED, RECOVERED, REWRITE, SOURCE, reply
from test_paragraph_sentences import affirmative

from thesis_tool import adapter as adapter_module
from thesis_tool.adapter import (
    REWRITE_SYSTEM_PROMPT,
    call_limit,
    num_predict,
    word_count,
)

KEEP_REST = (
    "Return the whole text. Change only what is listed and keep every other sentence "
    "as it is."
)


def adapt(profiler, version, replies, *, text=SOURCE, level="B1", keywords=(),
          i_plus_1=False, **options):  # fmt: skip
    client = FakeOllama(*replies)
    adapter = Adapter(profiler, client, clock=lambda: 1000.0, experiments=VERSIONS[version])
    result = adapter.adapt(
        text, level, i_plus_1, list(keywords),
        "experimental_i_plus_1" if i_plus_1 else "experimental_without_i_plus_1",
        **options,
    )  # fmt: skip
    return result, client


def messages(client, index):
    return [(m["role"], m["content"]) for m in client.calls[index]["messages"]]


# --- E1: the second attempt shows the model its own first draft ---


def test_e1_sends_the_second_attempt_as_a_conversation_with_the_first_draft(profiler):
    result, client = adapt(profiler, "E1", [reply(REWRITE), reply(REWRITE)])

    first, second = messages(client, 0), messages(client, 1)
    assert first[0] == ("system", REWRITE_SYSTEM_PROMPT) and len(first) == 2
    assert second[:2] == first  # the system message and the original prompt, unchanged
    assert second[2] == ("assistant", json.dumps({"adapted_text": REWRITE}))
    role, correction = second[3]
    assert role == "user" and len(second) == 4
    assert correction.startswith("Correct your previous rewrite: ")
    assert correction.endswith(KEEP_REST)
    assert "<source>" not in correction  # the source is sent once, in the prompt
    assert result.attempts == 2


def test_e1_leaves_out_the_keep_line_after_a_copied_first_draft(profiler):
    _, client = adapt(profiler, "E1", [reply(SOURCE), reply(REWRITE)])

    (_, correction) = messages(client, 1)[3]
    assert "copied the source" in correction
    assert KEEP_REST not in correction


def test_e1_behaves_as_e0_after_an_invalid_first_reply(profiler):
    _, e1 = adapt(profiler, "E1", ["not json", reply(REWRITE)])
    _, e0 = adapt(profiler, "E0", ["not json", reply(REWRITE)])

    assert messages(e1, 1) == messages(e0, 1)
    assert len(messages(e1, 1)) == 2


def test_e1_puts_the_keyword_restore_feedback_in_the_correction(profiler):
    _, client = adapt(profiler, "E1", [reply(DROPPED), reply(REWRITE)], keywords=["meticulous"])

    (_, correction) = messages(client, 1)[3]
    assert 'restore "meticulous" exactly, adding no new explanation' in correction
    assert messages(client, 1)[2] == ("assistant", json.dumps({"adapted_text": DROPPED}))


def test_e1_keeps_the_sentence_repair_as_the_third_attempt_and_the_cap(profiler):
    result, client = adapt(
        profiler, "E1", [reply(REWRITE), reply(DROPPED)] + [reply(RECOVERED)] * 6,
        keywords=["meticulous"],
    )  # fmt: skip

    assert result.attempts == 3
    assert "<sentence>" in client.prompt(2)  # the E0 repair, not a third rewrite
    assert max(e["attempt"] for e in result.attempt_log) <= 3


def test_e1_conversation_calls_keep_their_time_limit_and_token_budget(profiler):
    _, client = adapt(profiler, "E1", [reply(REWRITE), reply(REWRITE)])

    predict = num_predict(word_count(SOURCE))
    for call in client.calls:
        assert call["options"]["num_predict"] == predict  # no key allowance outside E2
        assert call["timeout"] == pytest.approx(call_limit(predict))


# --- E2: one required key per paragraph ---

from golden_scenarios import ARTICLE, ARTICLE_MERGED

ARTICLE_PARAGRAPHS = ARTICLE_MERGED.split(" Some people first")[0], (
    "Some people first" + ARTICLE_MERGED.split(" Some people first")[1].split(" If the")[0]
), "If the" + ARTICLE_MERGED.split(" If the")[1]
KEYED = {f"p{i}": paragraph for i, paragraph in enumerate(ARTICLE_PARAGRAPHS)}
F1_EXAMPLE = (
    'Input: <source>p0: The bus was late.</source>\n'
    'JSON Output: {"p0": "The bus did not arrive on time."}'
)


def test_e2_asks_for_one_required_key_per_paragraph(profiler):
    _, client = adapt(profiler, "E2", [KEYED, KEYED], text=ARTICLE, level="A2")

    call = client.calls[0]
    shape = call["format"]
    assert shape["required"] == ["p0", "p1", "p2"]
    assert set(shape["properties"]) == {"p0", "p1", "p2"}
    assert shape["additionalProperties"] is False
    system, prompt = call["messages"][0]["content"], call["messages"][1]["content"]
    assert system.endswith(F1_EXAMPLE) and "adapted_text" not in system
    paragraphs = ARTICLE.split("\n\n")
    assert prompt.endswith(
        "<source>\n" + "\n\n".join(f"p{i}: {p}" for i, p in enumerate(paragraphs))
        + "\n</source>"
    )


def test_e2_adds_8_tokens_per_key_to_the_budget_and_the_time_limit(profiler):
    _, client = adapt(profiler, "E2", [KEYED, KEYED], text=ARTICLE, level="A2")

    predict = num_predict(word_count(ARTICLE)) + 8 * 3
    assert client.calls[0]["options"]["num_predict"] == predict
    assert client.calls[0]["timeout"] == pytest.approx(call_limit(predict))


def test_e2_joins_the_paragraphs_with_the_source_breaks_without_restoring_them(
    profiler, monkeypatch
):
    def refuse(*_):
        raise AssertionError("_restore_breaks must not touch a keyed reply")

    monkeypatch.setattr(adapter_module, "_restore_breaks", refuse)
    result, _ = adapt(profiler, "E2", [KEYED, KEYED], text=ARTICLE, level="A2")

    assert result.adapted_text == "\n\n".join(ARTICLE_PARAGRAPHS)
    assert not any(w.startswith("Paragraph breaks differ") for w in result.warnings)


def test_e2_keeps_an_extra_break_inside_a_key_visible(profiler):
    split = dict(KEYED, p1=KEYED["p1"].replace(". ", ".\n\n", 1))
    result, _ = adapt(profiler, "E2", [split, split], text=ARTICLE, level="A2")

    assert any(w.startswith("Paragraph breaks differ") for w in result.warnings)


def test_e2_uses_the_current_format_for_a_one_paragraph_block(profiler):
    _, e2 = adapt(profiler, "E2", [reply(REWRITE), reply(REWRITE)])
    _, e0 = adapt(profiler, "E0", [reply(REWRITE), reply(REWRITE)])

    assert e2.calls == e0.calls


def test_e2_asks_again_for_the_keys_after_an_invalid_reply(profiler):
    _, client = adapt(profiler, "E2", ["not json", KEYED], text=ARTICLE, level="A2")

    retry = client.calls[1]["messages"][-1]["content"].splitlines()[-1]
    assert retry == "Your previous reply was not valid JSON. Return every key, p0 to p2."


def test_e2_with_the_draft_sends_the_keyed_draft_back(profiler):
    _, client = adapt(profiler, "ALL", [KEYED] * 3, text=ARTICLE, level="A2")

    assert messages(client, 1)[2] == ("assistant", json.dumps(KEYED))
    assert client.calls[1]["format"]["required"] == ["p0", "p1", "p2"]


def test_the_text_limit_counts_the_key_allowance_only_in_e2():
    from thesis_tool.adapter import text_limit

    blocks = [ARTICLE]
    words = word_count(ARTICLE)
    assert text_limit(blocks) == pytest.approx(3 * call_limit(num_predict(words)))
    assert text_limit(blocks, keyed=True) == pytest.approx(
        3 * call_limit(num_predict(words) + 24)
    )


# --- E1b: a third attempt that is not needed for keywords corrects the latest draft ---

SECOND = REWRITE.replace("truly awful", "very bad")


def test_e1b_uses_the_third_attempt_to_correct_the_latest_draft(profiler):
    result, client = adapt(profiler, "E1b", [reply(REWRITE), reply(SECOND), reply(REWRITE)])

    assert len(client.calls) == 3 and result.attempts == 3
    third = messages(client, 2)
    assert third[:2] == messages(client, 0)
    assert third[2] == ("assistant", json.dumps({"adapted_text": SECOND}))
    assert third[3][1].startswith("Correct your previous rewrite: ")
    assert third[3][1].endswith(KEEP_REST)
    assert [e.get("draft_shown", False) for e in result.attempt_log] == [False, True, True]


def test_e1b_restores_keywords_lost_by_both_drafts_in_the_third_pass(profiler):
    _, client = adapt(
        profiler, "E1b", [reply(DROPPED), reply(DROPPED), reply(REWRITE)],
        keywords=["meticulous"],
    )  # fmt: skip

    third = messages(client, 2)
    assert third[2] == ("assistant", json.dumps({"adapted_text": DROPPED}))
    assert 'restore "meticulous" exactly' in third[3][1]


def test_e1b_keeps_the_sentence_repair_when_a_kept_keyword_was_lost(profiler):
    result, client = adapt(
        profiler, "E1b", [reply(REWRITE), reply(DROPPED)] + [reply(RECOVERED)] * 6,
        keywords=["meticulous"],
    )  # fmt: skip

    assert "<sentence>" in client.prompt(2)
    assert result.attempts == 3


def test_e1b_makes_no_third_pass_when_only_negation_still_fails(profiler):
    client = FakeOllama(reply(REWRITE), reply(SECOND), reply(REWRITE))
    adapter = Adapter(profiler, client, clock=lambda: 1000.0, experiments=VERSIONS["E1b"])
    verify, seen = adapter._verify, []

    def only_negation_left(*args, **kwargs):
        checked = verify(*args, **kwargs)
        seen.append(checked)
        return checked._replace(failures={"negation": "x"}) if len(seen) == 2 else checked

    adapter._verify = only_negation_left
    result = adapter.adapt(SOURCE, "B1", False, [], "experimental_without_i_plus_1")

    assert len(client.calls) == 2 and result.attempts == 2


def test_e1b_makes_no_third_pass_after_an_invalid_second_reply(profiler):
    result, client = adapt(profiler, "E1b", [reply(REWRITE), "not json", reply(REWRITE)])

    assert len(client.calls) == 2 and result.attempts == 2


def test_e1b_keeps_the_cap_of_three_attempts_and_a_limit_for_every_call(profiler):
    result, client = adapt(profiler, "E1b", [reply(REWRITE)] * 9)

    assert len(client.calls) == 3
    assert max(e["attempt"] for e in result.attempt_log) == 3
    predict = num_predict(word_count(SOURCE))
    assert all(c["timeout"] == pytest.approx(call_limit(predict)) for c in client.calls)


# --- E4: source sentences kept nearly unchanged and still hard ---

MIXED = (
    "The municipal council has approved an ambitious proposal to transform the "
    "derelict railway depot into a community garden. The garden will open in May. "
    "Residents had campaigned persistently for several years. Children can play "
    "there after school. Critics questioned whether the contaminated soil could "
    "sustain vegetables. Many people like the idea."
)
HARD_1, HARD_2 = MIXED.split(". ")[0] + ".", "Residents had campaigned persistently for several years."
EASY_KEPT = (
    "The town has said yes to a big plan to turn the old train building into a garden "
    "for everyone. The garden will open in May. People who live there asked for it "
    "for many years. Children can play there after school. Some people asked if the "
    "dirty ground could grow food. Many people like the idea."
)
TWO_HARD = EASY_KEPT.replace(EASY_KEPT.split(". ")[0] + ".", HARD_1).replace(
    "People who live there asked for it for many years.", HARD_2
)
ONE_HARD = EASY_KEPT.replace(EASY_KEPT.split(". ")[0] + ".", HARD_1)


def checks(result):
    return [set(e["failed_checks"]) for e in result.attempt_log if "failed_checks" in e]


def test_e4_fails_a_rewrite_that_keeps_over_a_quarter_of_source_sentences_hard(profiler):
    result, client = adapt(profiler, "E4", [reply(TWO_HARD), reply(EASY_KEPT)],
                           text=MIXED, level="A2")  # fmt: skip

    first = checks(result)[0]
    assert "kept_hard" in first and not first & {"copy", "near_copy"}
    retry = client.prompt(1).splitlines()[-1]
    assert f"“{HARD_1}”" in retry and f"“{HARD_2}”" in retry
    assert "kept_hard" not in checks(result)[1]
    _, e0 = adapt(profiler, "E0", [reply(TWO_HARD), reply(EASY_KEPT)], text=MIXED, level="A2")
    assert "copied the source" in e0.prompt(1)  # E0 called the same reply a copy


@pytest.mark.parametrize("adapted", [EASY_KEPT, ONE_HARD], ids=["easy kept", "one of six"])
def test_e4_allows_easy_sentences_and_up_to_a_quarter_kept_hard(profiler, adapted):
    result, _ = adapt(profiler, "E4", [reply(adapted)] * 2, text=MIXED, level="A2")

    assert not any({"kept_hard", "copy", "near_copy"} & c for c in checks(result))


def test_e4_counts_a_long_kept_sentence_without_hard_words(profiler):
    adapter = Adapter(profiler, FakeOllama(), experiments=VERSIONS["E4"])
    long_easy = (
        "Every morning the children walk to the small school near the river with "
        "their friends and their dogs and they sing songs."
    )
    assert word_count(long_easy) > 20

    assert adapter._kept_hard(long_easy, long_easy, {}) == [long_easy]
    assert adapter._kept_hard("The dog is happy.", "The dog is happy.", {}) == []


def test_e4_replaces_the_copy_entries_in_the_ranking_when_lowering(profiler):
    result, _ = adapt(profiler, "E4", [reply(TWO_HARD), reply(EASY_KEPT)],
                      text=MIXED, level="A2")  # fmt: skip

    ranking = list(result.attempt_log[0]["ranking"])
    assert ranking[:3] == ["no_leak", "no_kept_hard", "fewer_missing_keywords"]
    assert not {"no_copy", "no_echo_copy", "no_near_copy"} & set(ranking)
    assert result.attempt_log[0]["ranking"]["no_kept_hard"] is False


def test_e4_keeps_the_copy_check_when_not_lowering(profiler):
    result, _ = adapt(profiler, "E4", [reply(SOURCE), reply(REWRITE)], level="C1")

    assert "copy" in checks(result)[0]
    assert "no_copy" in result.attempt_log[0]["ranking"]


def test_e4_warns_the_researcher_about_sentences_kept_hard(profiler):
    result, _ = adapt(profiler, "E4", [reply(TWO_HARD)] * 2, text=MIXED, level="A2")

    assert any(w.startswith("Source sentences were kept nearly unchanged") for w in result.warnings)


def test_all_leaves_out_the_keep_line_after_sentences_kept_hard(profiler):
    _, client = adapt(profiler, "ALL", [reply(TWO_HARD)] * 3, text=MIXED, level="A2")

    correction = messages(client, 1)[3][1]
    assert "kept" in correction and KEEP_REST not in correction


def test_the_copy_rule_values_are_70_20_and_25_percent():
    from thesis_tool.adapter import (
        KEPT_HARD_SHARE,
        KEPT_LONG_WORDS,
        KEPT_SENTENCE_OVERLAP,
    )

    assert (KEPT_SENTENCE_OVERLAP, KEPT_LONG_WORDS, KEPT_HARD_SHARE) == (0.70, 20, 0.25)


# --- every version: no prompt asks for an explanation when explanations are off ---


@pytest.mark.parametrize("version", ["E1", "E1b", "E2", "E4", "ALL"])
def test_no_version_asks_for_an_explanation_when_explanations_are_off(profiler, version):
    from golden_scenarios import ARTICLE_SPLIT

    leaked = REWRITE.replace("truly awful", "in your own words")
    contents = []
    for replies, text, level in (
        (["not json", reply(REWRITE)], SOURCE, "B1"),
        ([reply(leaked), reply(DROPPED), reply(RECOVERED)], SOURCE, "B1"),
        ([reply(DROPPED), reply(DROPPED), reply(RECOVERED)], SOURCE, "B1"),
        ([reply(SOURCE), reply(REWRITE)], SOURCE, "B1"),
        ([reply(TWO_HARD), reply(EASY_KEPT)], MIXED, "A2"),
        ([KEYED, reply(ARTICLE_SPLIT)], ARTICLE, "A2"),
    ):
        spare = [replies[-1]] * 6
        _, client = adapt(profiler, version, replies + spare, text=text, level=level,
                          keywords=["meticulous"] if text == SOURCE else [])  # fmt: skip
        contents += [m["content"] for call in client.calls for m in call["messages"]]

    assert any("<sentence>" in c for c in contents)  # the repair branch was reached
    assert [found for c in contents if (found := affirmative(c))] == []


# --- the stress script records each turn and each raw reply ---


def test_watch_prompts_records_the_draft_turn_and_every_raw_reply(profiler):
    replies = [reply(REWRITE), "not json", reply(SECOND), reply(REWRITE)]
    outcomes, prompts = [], None
    for watched in (False, True):
        client = FakeOllama(*replies)
        adapter = Adapter(profiler, client, clock=lambda: 1000.0, experiments=VERSIONS["E1b"])
        prompts = run_stress.watch_prompts(adapter) if watched else None
        result = adapter.adapt(SOURCE, "B1", False, [], "experimental_without_i_plus_1")
        outcomes.append((result.adapted_text, client.calls))

    assert outcomes[0] == outcomes[1]  # watching changed nothing
    assert [p["reply"] for p in prompts] == [
        json.dumps(r) if isinstance(r, dict) else r for r in replies[: len(prompts)]
    ]
    assert all(p["kind"] == "rewrite" and p["prompt"].startswith("Rewrite") for p in prompts)
    assert prompts[0]["draft"] is None and prompts[1]["draft"] is not None
    assert prompts[1]["retry"].startswith("Correct your previous rewrite:")
