"""Rehaul Stage 1b, Part E: the gates fixed before the runs, on invented measures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_1b  # noqa: E402


def text(level, composite, lexical=2.0, targets=(), keep=(), lost=()):
    return {"level": level, "composite": composite, "lexical": lexical,
            "missing_targets": list(targets), "missing_keep": list(keep),
            "names_numbers_lost": list(lost)}  # fmt: skip


def group(a2_scores, plus_scores):
    a2 = {f"P{i}": text("A2", s) for i, s in enumerate(a2_scores)}
    plus = {f"P{i}": text("A2+", s, lexical=2.05) for i, s in enumerate(plus_scores)}
    return a2, plus


def test_pairs_use_the_pair_rule_and_report_the_lexical_gap():
    a2, plus = group([2.0, 2.0], [2.3, 2.1])
    paired = report_1b.pairs(a2, plus)
    assert paired["passed"] == 1 and paired["of"] == 2  # a gap of 0.1 fails
    assert paired["by_passage"]["P0"]["lexical_gap"] == 0.05
    assert paired["lexical_gap_mean"] == 0.05
    assert paired["wilson_95"][0] < 0.5 < paired["wilson_95"][1]


def test_all_three_gates_hold_at_their_limits():
    a2, plus = group([1.75, 2.0, 2.2, 2.25, 3.0, 1.5], [2.25, 2.5, 2.7, 2.75, 2.2, 3.0])
    a2["P0"]["missing_keep"] = ["soil", "carbon"]
    plus["P1"]["names_numbers_lost"] = ["2019", "Maria Lopez"]
    result = report_1b.gates(a2, plus, {"passed": 4})
    assert result["1_bands"] == {"A2_in_1.75-2.25": 4, "A2+_in_2.25-2.75": 4, "pass": True}
    assert result["3_content"]["pass"] is True
    assert result["all_pass"] is True


def test_each_gate_fails_on_its_own():
    a2, plus = group([2.0] * 3 + [3.0] * 3, [2.5] * 6)
    assert report_1b.gates(a2, plus, {"passed": 6})["1_bands"]["pass"] is False
    a2, plus = group([2.0] * 6, [2.5] * 6)
    assert report_1b.gates(a2, plus, {"passed": 3})["2_pairs"]["pass"] is False
    plus["P2"]["missing_targets"] = ["erosion"]
    assert report_1b.gates(a2, plus, {"passed": 6})["3_content"]["pass"] is False
    plus["P2"]["missing_targets"] = []
    a2["P0"]["missing_keep"] = ["soil", "carbon", "farming"]
    assert report_1b.gates(a2, plus, {"passed": 6})["all_pass"] is False


def test_the_reading_draws_two_easier_and_one_harder_passage_and_labels_each_text(tmp_path):
    import json

    import reading_1b
    from openpyxl import load_workbook

    corpus = [{"id": f"{g[0].upper()}{i}", "group": g, "source_text": f"Source {g} {i}."}
              for g in ("easier", "harder") for i in range(6)]  # fmt: skip
    passages = tmp_path / "passages.json"
    passages.write_text(json.dumps({"passages": corpus}), encoding="utf-8")
    for name in ("a2", "a2plus"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text("".join(
            json.dumps({"id": p["id"], "text": f"{name} text of {p['id']}."}) + "\n"
            for p in corpus), encoding="utf-8")  # fmt: skip
    chosen = reading_1b.draw(corpus)
    assert [p["group"] for p in chosen] == ["easier", "easier", "harder"]
    assert chosen == reading_1b.draw(corpus)  # seeded
    out = tmp_path / "reading"
    reading_1b.main(["--passages", str(passages), "--a2", str(tmp_path / "a2"),
                     "--a2plus", str(tmp_path / "a2plus"), "--out-dir", str(out)])  # fmt: skip
    page = (out / "reading.html").read_text(encoding="utf-8")
    assert page.count("<h3>A2 version</h3>") == 3 and page.count("<h3>A2+ version</h3>") == 3
    rows = list(load_workbook(out / "rating_sheet.xlsx").active.iter_rows(values_only=True))
    assert rows[0][2].startswith("Could you use it in class?")
    assert [r[1] for r in rows[1:]] == ["A2", "A2+"] * 3
