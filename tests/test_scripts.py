"""The benchmark scripts: options that select passages and how results are written."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stress  # noqa: E402

from thesis_tool.storage import text_file_id  # noqa: E402


@pytest.fixture
def stress(monkeypatch, tmp_path):
    """run_stress with the model, profiler and git replaced: records the ids it runs."""
    corpus = tmp_path / "corpus.json"
    # Any passages file: "keywords" and "discipline" may be left out.
    passages = [{"id": f"P{n:02d}"} for n in range(1, 6)]
    corpus.write_text(json.dumps({"passages": passages}), encoding="utf-8")
    ran: list[str] = []

    def run_passage(_profiler, _adapter, passage, _settings):
        ran.append(passage["id"])
        row = {"source_level": "B2", "adapted_level": "A2", "missing_keywords": "[]",
               "elapsed_ms": 1}  # fmt: skip
        counts = {"lake": 2}
        return {
            "id": passage["id"], "summary_row": row,
            "source_text": "A lake.\r\nA lake.", "adapted_text": "A lake.",
            "adaptation": {"measures": {"source_target_counts": counts,
                                        "adapted_target_counts": {"lake": 1}}},
            "keyword_verification": {"attempt_log": []},
        }  # fmt: skip

    class NoAdapter:  # nothing to watch: run_passage is replaced
        def _rewrite(self, *_):
            raise AssertionError

        _verify = _ask = _rewrite
        _client = None  # the chat client that watch_prompts records replies from

    monkeypatch.setattr(run_stress, "run_passage", run_passage)
    monkeypatch.setattr(run_stress, "get_profiler", lambda: None)
    monkeypatch.setattr(run_stress, "Adapter", lambda *_, **__: NoAdapter())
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


def test_each_result_records_exposure_auto_explain_and_file_ids(stress):
    main, _ = stress
    _, out = main("--limit", "1", "--auto-explain")
    (line,) = (out / run_stress.JSONL_NAME).read_text(encoding="utf-8").splitlines()
    result = json.loads(line)

    assert result["exposure"] == {"source": {"lake": 2}, "adapted": {"lake": 1}}
    assert result["auto_explain"] is True
    assert result["source_text_file_id"] == text_file_id("A lake.\nA lake.")
    assert result["final_text_file_id"] == text_file_id("A lake.")
    assert result["attempts"] == []
    assert result["keyword_meta"] == []  # the passage had no "keywords" entry


def test_attempt_logging_records_every_attempt_and_changes_nothing():
    from fakes import FakeOllama
    from thesis_tool.adapter import Adapter
    from thesis_tool.profiler import get_profiler

    profiler = get_profiler()
    source = (
        "The meticulous researchers decided to abandon the plausible plan because "
        "their dog was sick and the weather was very bad."
    )
    # The first reply copies the source (a failed check), the second is accepted.
    replies = [
        {"adapted_text": source},
        {"adapted_text": "The careful researchers chose to stop the plausible plan "
                         "because their dog was ill and the weather was bad."},
    ]  # fmt: skip
    entry = {"id": "T1", "discipline": "", "source_text": source, "target_keywords": ["plausible"]}
    settings = {"condition": "experimental_i_plus_1", "target_level": "A2+",
                "model": "qwen3.5:9b", "auto_explain": False}  # fmt: skip
    outcomes = []
    for watched in (False, True):
        fake = FakeOllama()
        fake.replies.extend(replies * 4)
        adapter = Adapter(profiler, fake)
        blocks = run_stress.watch_attempts(adapter) if watched else None
        result = run_stress.run_passage(profiler, adapter, entry, settings)
        outcomes.append((result["adapted_text"], len(fake.calls)))
    rows = run_stress.attempt_rows(profiler, blocks, result["keyword_verification"]["attempt_log"])

    assert outcomes[0] == outcomes[1]  # watching changed neither the text nor the calls
    assert [r["attempt"] for r in rows] == list(range(1, len(rows) + 1))
    assert len(rows) >= 2 and sum(r["won"] for r in rows) == 1
    first = rows[0]
    assert "copy" in first["failed_checks"] and not first["won"]
    assert set(first) == {
        "block", "attempt", "block_composite", "block_level", "hard_words",
        "missing_keywords", "negation_losses", "numbers_losses", "caution_losses",
        "failed_checks", "won",
    }  # fmt: skip
    assert isinstance(first["block_composite"], float) and first["block_level"]


def test_prompt_logging_records_every_prompt_and_changes_nothing():
    from fakes import FakeOllama
    from thesis_tool.adapter import Adapter
    from thesis_tool.profiler import get_profiler

    profiler = get_profiler()
    source = (
        "The meticulous researchers decided to abandon the plausible plan because "
        "their dog was sick and the weather was very bad."
    )
    replies = [
        {"adapted_text": source},
        {"adapted_text": "The careful researchers chose to stop the plausible plan "
                         "because their dog was ill and the weather was bad."},
    ]  # fmt: skip
    entry = {"id": "T1", "discipline": "", "source_text": source, "target_keywords": ["plausible"]}
    settings = {"condition": "experimental_i_plus_1", "target_level": "A2+",
                "model": "qwen3.5:9b", "auto_explain": False}  # fmt: skip
    outcomes = []
    for watched in (False, True):
        fake = FakeOllama()
        fake.replies.extend(replies * 4)
        adapter = Adapter(profiler, fake)
        prompts = run_stress.watch_prompts(adapter) if watched else None
        result = run_stress.run_passage(profiler, adapter, entry, settings)
        outcomes.append((result["adapted_text"], len(fake.calls)))

    assert outcomes[0] == outcomes[1]  # watching changed neither the text nor the calls
    assert len(prompts) == len(fake.calls)
    rewrites = [p for p in prompts if p["kind"] == "rewrite"]
    first, retry = rewrites[0], rewrites[1]
    assert first["prompt"].startswith("Rewrite the source text.") and first["retry"] == ""
    assert first["words"] == len(first["prompt"].split())
    assert first["chars"] == len(first["prompt"])
    assert retry["retry"].startswith("Correct your previous rewrite:")
    assert retry["retry_words"] == len(retry["retry"].split())
    assert retry["retry_chars"] == len(retry["retry"])


def test_check_pairs_reads_a_jsonl_file_or_an_audit_file(tmp_path, capsys):
    lower = write_run(tmp_path / "a", {"P1": ("A2+", "A2+", 2.5)})
    upper = write_run(tmp_path / "b", {"P1": ("B1", "B1", 2.9)})
    rows = [json.loads(line) for line in (upper / "results.jsonl").read_text().splitlines()]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"settings": {}, "results": rows}), encoding="utf-8")

    assert check_pairs.main([str(lower / "results.jsonl"), str(audit)]) == 0

    assert "Pass (both parts): 1 of 1 (100%; 95% Wilson CI 20.7% to 100.0%)" in capsys.readouterr().out


def test_attempt_rows_skip_attempts_that_left_no_candidate():
    from thesis_tool.adapter import BlockRewrite
    from thesis_tool.profiler import get_profiler

    candidate = BlockRewrite("The dog ran home.", 2, [], {}, 0, 0.7, {})
    log = [
        {"block": 1, "attempt": 1, "timed_out": True, "calls": []},
        {"block": 1, "attempt": 2, "failed_checks": [], "won": True},
    ]

    rows = run_stress.attempt_rows(get_profiler(), [[candidate]], log)

    assert [(r["attempt"], r["won"]) for r in rows] == [(2, True)]
