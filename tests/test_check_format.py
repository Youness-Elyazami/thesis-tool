"""Rehaul Stage 0 Part A: the format check's passage, schemas and placement scoring."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_format as cf  # noqa: E402


def test_passage_has_the_planned_shape_and_unique_markers():
    assert [len(p) for p in cf.PASSAGE] == [2, 2, 3, 3, 4]
    text = cf.source_text()
    assert 230 <= len(re.findall(r"\w+(?:'\w+)*", text)) <= 270
    for paragraph in cf.PASSAGE:
        for sentence, marker in paragraph:
            assert marker in sentence
            pattern = rf"(?<!\w){re.escape(marker)}(?!\w)"
            assert len(re.findall(pattern, text)) == 1, marker


def test_schemas_require_every_key():
    assert cf.schema("F0")["required"] == ["adapted_text"]
    assert cf.schema("F1")["required"] == ["p0", "p1", "p2", "p3", "p4"]
    f2 = cf.schema("F2")
    assert f2["properties"]["p4"]["required"] == ["s0", "s1", "s2", "s3"]
    assert cf.key_count("F2") == 5 + 14


def test_labelled_source_uses_the_schema_labels():
    assert cf.labelled_source("F1").startswith("p0: When the harbour")
    assert "p4:\ns0: Today" in cf.labelled_source("F2")


def _f2_reply(move_raman_to_p3=False):
    reply = {
        f"p{i}": {f"s{j}": f"About {m}." for j, (_, m) in enumerate(p)}
        for i, p in enumerate(cf.PASSAGE)
    }
    if move_raman_to_p3:
        reply["p3"]["s2"] += " About Raman."
        reply["p4"]["s2"] = "Someone argued."
    return reply


def test_f2_placement_by_sentence_key():
    verdicts, by_paragraph = cf.placements("F2", _f2_reply(move_raman_to_p3=True))
    assert verdicts["Raman"] == "misplaced" and by_paragraph["Raman"] == "misplaced"
    assert list(verdicts.values()).count("right") == 13


def test_f1_and_f0_placement_by_paragraph():
    f1 = {f"p{i}": " ".join(m for _, m in p) for i, p in enumerate(cf.PASSAGE)}
    f1["p0"] = f1["p0"].replace("1873", "")
    verdicts, _ = cf.placements("F1", f1)
    assert verdicts["1873"] == "missing" and verdicts["Kestrelby"] == "right"
    f0 = {"adapted_text": "\n\n".join(f1.values())}
    assert cf.placements("F0", f0)[0] == verdicts


def test_shape_report_tells_trailing_junk_from_whitespace():
    good = json.dumps(_f2_reply())
    assert cf.shape_report("F2", good + "\n")["ran_on"] == "trailing whitespace"
    junk = cf.shape_report("F2", good + ' {"p0"')
    assert not junk["valid_json"] and junk["ran_on"] == "trailing junk"
    assert junk["exact_keys"] and junk["empty_values"] == 0
    empty = _f2_reply()
    empty["p1"]["s0"] = " "
    assert cf.shape_report("F2", json.dumps(empty))["empty_values"] == 1


def test_system_prompt_swaps_only_the_example():
    from thesis_tool.adapter import REWRITE_SYSTEM_PROMPT

    example = REWRITE_SYSTEM_PROMPT.split("\n", 1)[1]
    swapped = cf.system_prompt("F1", REWRITE_SYSTEM_PROMPT, example)
    assert swapped.split("\n", 1)[0] == REWRITE_SYSTEM_PROMPT.split("\n", 1)[0]
    assert '{"p0": "The bus did not arrive on time."}' in swapped


def test_spelled_out_numbers_count_as_their_marker():
    f1 = {f"p{i}": " ".join(m for _, m in p) for i, p in enumerate(cf.PASSAGE)}
    f1["p0"] = f1["p0"].replace("1873", "the year eighteen seventy three")
    f1["p3"] = f1["p3"].replace("96", "ninety-six")
    verdicts, _ = cf.placements("F1", f1)
    assert verdicts["1873"] == verdicts["96"] == "right"
    assert not cf.marker_pattern("31").search("1931")


def test_f0_placement_uses_stat_break_restoration():
    flat = " ".join(" ".join(s for s, _ in p) for p in cf.PASSAGE)  # breaks lost
    verdicts, _ = cf.placements("F0", {"adapted_text": flat})
    assert list(verdicts.values()).count("right") == 14
