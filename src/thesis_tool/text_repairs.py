"""Step 1 clean-up of text copied from PDFs, shown to the researcher and undoable.

Only damage that PDF text extraction is known to cause is repaired: ligature
characters, invisible control characters, "¯" and "®" standing for "fl" and "fi", and
a hyphen left split by a line break. A word that has lost its ligature letters
("dierences") is only suggested. Every item is listed with before -> after, and
`flips` reverses an item's default (undo a repair, accept a suggestion).
"""

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel
from wordfreq import zipf_frequency

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
# Old PDF fonts encode the fl and fi ligatures as these two symbols.
SYMBOLS = {"¯": "fl", "®": "fi"}
# The letters a dropped ligature takes with it: "dierences" for "differences".
LOST = ("ff", "fi", "fl", "ffi", "ffl")
# A suggestion needs a rare word that becomes a common one.
LOST_MAX_ZIPF = 2.5
LOST_MIN_ZIPF = 3.5
# "pre- and post-test": a suspended hyphen before a coordinator stays split.
SUSPENDED = {"and", "or", "nor", "to", "versus", "vs"}
KEEP = {"\n", "\t"}

Kind = Literal["ligature", "invisible", "symbol", "hyphen", "lost_letters"]
# Shown beside each item: a ligature looks the same before and after in most fonts.
DESCRIPTIONS = {
    "ligature": "ligature character spelled out",
    "invisible": "invisible character removed",
    "symbol": "“¯” or “®” read as fl or fi",
    "hyphen": "hyphen split by a line break joined",
    "lost_letters": "letters lost with a ligature",
}


def _invisible(char: str) -> bool:
    return char not in KEEP and unicodedata.category(char) in ("Cc", "Cf")


def _word_char(char: str) -> bool:
    return char.isalpha() or char in SYMBOLS or _invisible(char)


SPLIT_HYPHEN = re.compile(r"(?<![^\W\d_])([^\W\d_]+)-[ \t]+([a-z][^\W\d_]*)")


class TextRepair(BaseModel):
    kind: Kind
    before: str
    after: str
    count: int = 1
    applied: bool = True
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement) in the input

    @property
    def suggested(self) -> bool:
        """A guess that stays off unless the researcher accepts it."""
        return self.kind == "lost_letters"

    @property
    def description(self) -> str:
        return DESCRIPTIONS[self.kind]

    @property
    def flipped(self) -> bool:
        """Whether the researcher reversed this item's default."""
        return self.applied == self.suggested

    def record(self) -> dict:
        """The item as stored in the study log, without offsets."""
        return self.model_dump(exclude={"edits"})


def _known(word: str) -> bool:
    return zipf_frequency(word.lower(), "en") > 0


def _spelled(run: str, table: dict[str, str]) -> str:
    """The run without invisible characters, with `table`'s characters spelled out."""
    return "".join(table.get(c, c) for c in run if not _invisible(c))


def _runs(text: str) -> Iterable[tuple[int, int]]:
    """Spans of maximal word runs, letters joined across symbols and invisibles."""
    start = None
    for i, char in enumerate(text + " "):
        if _word_char(char):
            start = i if start is None else start
        elif start is not None:
            yield start, i
            start = None


def _lost_letters(word: str) -> tuple[int, str] | None:
    """Where to insert which ligature letters to make the commonest word, if any."""
    if zipf_frequency(word, "en") >= LOST_MAX_ZIPF:
        return None
    frequency, position, letters = max(
        (zipf_frequency(word[:i] + letters + word[i:], "en"), i, letters)
        for i in range(len(word) + 1)
        for letters in LOST
    )
    return (position, letters) if frequency >= LOST_MIN_ZIPF else None


def _find(text: str) -> list[TextRepair]:
    """Every candidate repair, one edit per occurrence, in reading order."""
    found: list[TextRepair] = []
    for start, end in _runs(text):
        run = text[start:end]
        visible = _spelled(run, {})
        for i, char in enumerate(run):
            if _invisible(char):
                name = unicodedata.name(char, "CONTROL CHARACTER")
                found.append(
                    TextRepair(
                        kind="invisible",
                        before=f"U+{ord(char):04X} {name}",
                        after="",
                        edits=[(start + i, start + i + 1, "")],
                    )
                )
            elif char in LIGATURES:
                found.append(
                    TextRepair(
                        kind="ligature",
                        before=visible,
                        after=_spelled(run, LIGATURES),
                        edits=[(start + i, start + i + 1, LIGATURES[char])],
                    )
                )
        # "in¯uence", "®rst": a symbol directly before lowercase letters, and only
        # if the repaired run is a known word. "McMuffin®" and "LEGO® bricks" stay.
        symbols = [i for i, char in enumerate(run) if char in SYMBOLS]
        if (
            symbols
            and all(i + 1 < len(run) and run[i + 1].islower() for i in symbols)
            and _known(_spelled(run, LIGATURES | SYMBOLS))
        ):
            found.append(
                TextRepair(
                    kind="symbol",
                    before=visible,
                    after=_spelled(run, SYMBOLS),
                    edits=[(start + i, start + i + 1, SYMBOLS[run[i]]) for i in symbols],
                )
            )
        if re.fullmatch("[a-z]{3,}", run) and (lost := _lost_letters(run)):
            position, letters = lost
            found.append(
                TextRepair(
                    kind="lost_letters",
                    before=run,
                    after=run[:position] + letters + run[position:],
                    applied=False,  # a guess: applied only if the researcher accepts
                    edits=[(start + position, start + position, letters)],
                )
            )
    for match in SPLIT_HYPHEN.finditer(text):
        first, second = match[1], match[2]
        if second.lower() in SUSPENDED:
            continue
        # A word broken at the line end closes up ("inter- national"); a hyphenated
        # word keeps its hyphen ("non- ideological"). wordfreq decides which is commoner.
        closed = zipf_frequency(f"{first}{second}".lower(), "en") > zipf_frequency(
            f"{first}-{second}".lower(), "en"
        )
        found.append(
            TextRepair(
                kind="hyphen",
                before=f"{first}- {second}",
                after=f"{first}{'' if closed else '-'}{second}",
                # Delete the spaces, and the hyphen too when the word closes up.
                edits=[(match.end(1) + (0 if closed else 1), match.start(2), "")],
            )
        )
    found.sort(key=lambda r: r.edits[0][0])
    return found


def _grouped(found: list[TextRepair]) -> list[TextRepair]:
    """One item per kind and before -> after pair, keeping the first one's place."""
    items: dict[tuple[str, str, str], TextRepair] = {}
    for repair in found:
        key = repair.kind, repair.before, repair.after
        if key in items:
            items[key].count += 1
            items[key].edits += repair.edits
        else:
            items[key] = repair
    return list(items.values())


def repair_text(text: str, flips: Iterable[int] = ()) -> tuple[str, list[TextRepair]]:
    """The approved text and the listed repairs; `flips` reverses items by index."""
    repairs = _grouped(_find(text))
    for index in set(flips):
        if 0 <= index < len(repairs):
            repairs[index].applied = not repairs[index].applied
    edits = sorted(
        (edit for repair in repairs if repair.applied for edit in repair.edits),
        reverse=True,
    )
    for start, end, replacement in edits:
        text = text[:start] + replacement + text[end:]
    return text, repairs
