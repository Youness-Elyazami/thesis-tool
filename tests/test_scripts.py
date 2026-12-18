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


import check_pairs  # noqa: E402


def write_run(folder: Path, texts: dict[str, tuple[str, str, float]]) -> Path:
    """A results.jsonl with, per passage id, (target, adapted level, composite)."""
    folder.mkdir()
    lines = [
        json.dumps({
            "id": pid,
            "settings": {"condition": "experimental_i_plus_1"},
            "adaptation": {"target_level": target, "adapted_level": level},
            "after_profile": {"composite_score": composite},
        })
        for pid, (target, level, composite) in texts.items()
    ]  # fmt: skip
    (folder / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def test_check_pairs_prints_rates_with_wilson_intervals(tmp_path, capsys):
    lower = write_run(tmp_path / "a", {"P1": ("A2+", "A2+", 2.5), "P2": ("A2+", "A2+", 2.6),
                                       "P3": ("A2+", "B1", 2.76)})  # fmt: skip
    upper = write_run(tmp_path / "b", {"P1": ("B1", "B1", 2.9), "P2": ("B1", "B1", 2.8),
                                       "P3": ("B1", "B1", 3.1)})  # fmt: skip

    assert check_pairs.main([str(lower), str(upper)]) == 0

    out = capsys.readouterr().out
    assert "Pass (both parts): 1 of 3 (33%; 95% Wilson CI 6.1% to 79.2%)" in out
    assert "Level part alone: 2 of 3" in out
    assert "Gap part alone: 2 of 3" in out
    assert "3 of 3 pairs have both texts within one half-step" in out
    assert "1 of those 3 measure the same level or reverse" in out
    assert "P2: A2+ 2.60 -> B1 2.80 (steps +1, gap +0.20)" in out


@pytest.mark.parametrize(("extra", "expected"), [((), False), (("--auto-explain",), True)])
def test_auto_explain_is_off_unless_asked_and_recorded_in_the_settings(stress, extra, expected):
    main, _ = stress
    _, out = main("--limit", "1", *extra)
    audit = json.loads((out / run_stress.AUDIT_NAME).read_text(encoding="utf-8"))
    assert audit["settings"]["auto_explain"] is expected
