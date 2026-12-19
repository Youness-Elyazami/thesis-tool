"""Rehaul Stage 1 Parts E and F: the screen rules and the blind reading packet."""

import json
import random
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reading_packet  # noqa: E402
import screen_versions  # noqa: E402

E0 = {"missing_keywords": 9, "texts_leaked_instructions": 0, "texts_repeated_clauses": 1,
      "meaning_warnings": 17, "names_numbers_lost": 2, "outside_word_limit": 9,
      "invalid_or_unfinished": 1}  # fmt: skip
REPEAT = E0 | {"names_numbers_lost": 4}


@pytest.mark.parametrize(("change", "rule"), [
    ({"missing_keywords": 10}, "1:"),
    ({"texts_leaked_instructions": 1}, "2:"),
    ({"texts_repeated_clauses": 2}, "2:"),
    ({"meaning_warnings": 21}, "3:"),
    ({"names_numbers_lost": 6}, "4:"),
    ({"outside_word_limit": 12}, "5:"),
    ({"invalid_or_unfinished": 2}, "6:"),
])  # fmt: skip
def test_each_screen_rule_drops_a_version(change, rule):
    dropped = screen_versions.screen("E1", E0 | change, E0, REPEAT)
    assert len(dropped) == 1 and dropped[0].startswith(rule)


def test_the_screen_allows_the_stated_margins():
    near = E0 | {"meaning_warnings": 20, "names_numbers_lost": 5, "outside_word_limit": 11}
    assert screen_versions.screen("E1", near, E0, REPEAT) == []


def test_paragraph_key_versions_may_lose_no_more_than_the_worse_e0_run():
    assert screen_versions.screen("E2", E0 | {"names_numbers_lost": 4}, E0, REPEAT) == []
    dropped = screen_versions.screen("ALL", E0 | {"names_numbers_lost": 5}, E0, REPEAT)
    assert dropped and dropped[0].startswith("4 (strict)")


def test_five_passages_are_drawn_with_seed_42():
    ids = [f"BENCH-{n:02d}" for n in range(1, 13)]
    assert reading_packet.draw_passages(ids) == random.Random(42).sample(sorted(ids), 5)
    assert reading_packet.draw_passages(list(reversed(ids))) == reading_packet.draw_passages(ids)


@pytest.mark.parametrize("count", [2, 3, 5, 6])
def test_no_letter_stands_for_the_same_version_more_often_than_it_must(count):
    versions = [f"V{i}" for i in range(count)]
    orders = reading_packet.letter_orders(versions, 5, random.Random(7))
    most = -(-5 // count)
    for letter in range(count):
        for version in versions:
            assert sum(order[letter] == version for order in orders) <= most
    assert all(sorted(order) == versions for order in orders)
    if count > 2:
        assert len({tuple(o) for o in orders}) == 5


def run_folder(folder: Path, texts: dict[str, str]) -> Path:
    folder.mkdir()
    rows = [{"id": pid, "source_text": f"Source of {pid}.\n\nSecond paragraph.",
             "adapted_text": text} for pid, text in texts.items()]  # fmt: skip
    (folder / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return folder


def test_the_packet_shows_letters_only_and_keeps_the_key_apart(tmp_path, capsys):
    ids = [f"BENCH-{n:02d}" for n in range(1, 13)]
    one = run_folder(tmp_path / "e0", {i: f"First version of {i}." for i in ids})
    two = run_folder(tmp_path / "e1", {i: f"Second version of {i}." for i in ids})
    out, key = tmp_path / "packet", tmp_path / "key"

    assert reading_packet.main(["--version", "E0", str(one), "--version", "E1", str(two),
                                "--out-dir", str(out), "--key-dir", str(key)]) == 0  # fmt: skip

    page = (out / "reading_packet.html").read_text(encoding="utf-8")
    assert "E0" not in page and "E1" not in page and page.count("<h3>Text ") == 10
    assert page.count("<h3>Source</h3>") == 5
    rows = list(load_workbook(out / "rating_sheet.xlsx").active.values)
    assert rows[0] == reading_packet.COLUMNS and len(rows) == 11
    assert "E0" not in json.dumps(rows) and "E1" not in json.dumps(rows)
    printed = capsys.readouterr().out
    assert "E0" not in printed and "E1" not in printed  # the key is never printed
    answer = json.loads((key / "answer_key.json").read_text(encoding="utf-8"))
    assert sorted(answer["passages"]) == sorted(answer["letters"])
    assert all(sorted(v.values()) == ["E0", "E1"] for v in answer["letters"].values())
    assert not (out / "answer_key.json").exists()
    import hashlib
    digest = hashlib.sha256((key / "answer_key.json").read_bytes()).hexdigest()
    assert (out / "answer_key_sha256.txt").read_text(encoding="utf-8").startswith(digest)
