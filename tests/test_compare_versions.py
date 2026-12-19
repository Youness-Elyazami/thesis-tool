"""Rehaul Stage 1 Part C: the read-only comparison of versions (invented texts)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_versions as cv  # noqa: E402

SOURCE = " ".join(f"word{i}" for i in range(60)) + "."


def test_reply_text_reads_one_key_paragraph_keys_and_unfinished_json():
    assert cv.reply_text(json.dumps({"adapted_text": "A dog."})) == "A dog."
    assert cv.reply_text(json.dumps({"p1": "Two.", "p0": "One."})) == "One.\n\nTwo."
    assert cv.reply_text('{"adapted_text": "A long reply that never') == "A long reply that never"
    assert cv.reply_text('{"p0": "One.", "p1": "Tw') == "One.\n\nTw"
    assert cv.reply_paragraphs(json.dumps({"adapted_text": "One.\n\nTwo.\n\nThree."})) == 3


def test_a_copied_start_counts_only_when_new_text_follows():
    copied = SOURCE + " Then a simpler version of the same text."
    assert cv.copied_start(SOURCE, copied) == 60
    assert cv.copied_start(SOURCE, SOURCE) == 0  # nothing new follows
    assert cv.copied_start(SOURCE, "A new text. " + SOURCE) == 0


def test_the_deciding_ranking_entry_is_the_first_the_winner_wins():
    won = {"ranking": {"no_leak": True, "fewer_missing_keywords": -1, "fewer_hard_words": -40}}
    leaked = {"ranking": {"no_leak": False, "fewer_missing_keywords": 0, "fewer_hard_words": -9}}
    lost = {"ranking": {"no_leak": True, "fewer_missing_keywords": -2, "fewer_hard_words": -9}}

    assert cv.decided_by(won, leaked) == "no_leak"
    assert cv.decided_by(won, lost) == "fewer_missing_keywords"


def test_new_vague_words_are_counted_by_lemma_beyond_the_source():
    source = "The farmer keeps one thing in the barn."
    text = "The man keeps some things in a place. Something is there, someone said."
    assert cv.vague_new(source, text) == 3  # place, something, someone; thing was there


def test_names_and_numbers_missing_from_the_text_are_listed():
    source = "Miriam Ashdown met 380 volunteers in Kestrelby in 2019."
    text = "Miriam Ashdown met many helpers in the town in 2019."
    lost = cv.names_numbers_lost(source, text)
    assert "380" in lost and "Kestrelby" in lost and "2019" not in lost
