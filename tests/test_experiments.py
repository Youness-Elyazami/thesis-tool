"""Rehaul Stage 1: experiment switches (Part A) and the changes under test (Part B)."""

import json
import re
import sys
from pathlib import Path

import pytest

from fakes import FakeOllama
from golden_scenarios import SCENARIOS, run_scenario
from thesis_tool.adapter import Adapter
from thesis_tool.experiments import Experiments, VERSIONS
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
import run_stress  # noqa: E402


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
