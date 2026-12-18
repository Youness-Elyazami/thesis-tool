"""The benchmark scripts: options that select passages and how results are written."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stress  # noqa: E402


@pytest.fixture
def stress(monkeypatch, tmp_path):
    """run_stress with the model, profiler and git replaced: records the ids it runs."""
    corpus = tmp_path / "corpus.json"
    passages = [{"id": f"P{n:02d}", "keywords": []} for n in range(1, 6)]
    corpus.write_text(json.dumps({"passages": passages}), encoding="utf-8")
    ran: list[str] = []

    def run_passage(_profiler, _adapter, passage, _settings):
        ran.append(passage["id"])
        row = {"source_level": "B2", "adapted_level": "A2", "missing_keywords": "[]",
               "elapsed_ms": 1}  # fmt: skip
        return {"id": passage["id"], "summary_row": row}

    monkeypatch.setattr(run_stress, "run_passage", run_passage)
    monkeypatch.setattr(run_stress, "get_profiler", lambda: None)
    monkeypatch.setattr(run_stress, "Adapter", lambda *_: None)
    monkeypatch.setattr(run_stress, "chat_client", lambda _url: None)
    monkeypatch.setattr(run_stress, "commit", lambda: "abc1234")

    def main(*extra):
        out = tmp_path / "out"
        code = run_stress.main(["--corpus", str(corpus), "--out-dir", str(out), *extra])
        return code, out

    return main, ran


def test_limit_runs_only_the_first_passages_in_corpus_order(stress):
    main, ran = stress
    code, out = main("--limit", "3")
    assert code == 0
    assert ran == ["P01", "P02", "P03"]
    audit = json.loads((out / run_stress.AUDIT_NAME).read_text(encoding="utf-8"))
    assert audit["settings"]["limit"] == 3
    assert [r["id"] for r in audit["results"]] == ["P01", "P02", "P03"]


def test_limited_run_resumes_with_the_same_command(stress):
    main, ran = stress
    main("--limit", "2")
    ran.clear()
    code, _ = main("--limit", "2")
    assert code == 0 and ran == []


def test_without_limit_every_passage_runs_and_no_limit_is_recorded(stress):
    main, ran = stress
    _, out = main()
    assert ran == ["P01", "P02", "P03", "P04", "P05"]
    audit = json.loads((out / run_stress.AUDIT_NAME).read_text(encoding="utf-8"))
    assert "limit" not in audit["settings"]


def test_results_jsonl_uses_unix_line_endings(stress):
    main, _ = stress
    _, out = main("--limit", "2")
    raw = (out / run_stress.JSONL_NAME).read_bytes()
    assert raw.count(b"\n") == 2 and b"\r\n" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")
