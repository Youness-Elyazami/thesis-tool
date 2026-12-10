"""Titles of books, articles, journals and other works named in a source text.

Detected for the Step 2 drawer only, so the rewrite can keep them verbatim; the
CEFR diagnosis never sees this list.
"""

import re
from typing import NamedTuple

from spacy.tokens import Doc

# Medium words in the context, mapped to the medium a title is described as.
MEDIA = {
    "book": "book", "books": "book", "volume": "book", "novel": "book",
    "article": "article", "articles": "article", "essay": "article",
    "journal": "journal", "journals": "journal",
    "magazine": "magazine", "magazines": "magazine",
    "study": "study", "paper": "paper", "report": "report",
}  # fmt: skip
MEDIUM = re.compile(rf"\b({'|'.join(MEDIA)})\b", re.IGNORECASE)
FALLBACK = "work"
CONTEXT_CHARS = 60  # around a title, where its medium word is looked for
MAX_FRAGMENT_WORDS = 8
MIN_QUOTED_WORDS, MAX_QUOTED_WORDS = 2, 12
MAX_CUED_WORDS = 12
# Small words a Title Case title may contain in lower case.
MINOR = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on",
    "or", "the", "to", "with",
}  # fmt: skip

# "Curriculum in development. The title of this book ..." at a paragraph's start.
OPENING = re.compile(
    r"(?:^|\n\s*\n)\s*(?P<title>[^\s.!?\"“”][^.!?\n\"“”]*?)\.\s+"
    r"(?:the\s+title\s+of\s+)?this\s+(?P<medium>"
    r"book|volume|article|paper|study|journal|magazine|report)\b",
    re.IGNORECASE,
)
QUOTED = re.compile(r"\"([^\"\n]+)\"|“([^”\n]+)”")
# A cue, then the title in Title Case (or quoted, which QUOTED handles).
CUE = re.compile(
    r"\b(?P<cue>published\s+in|in\s+the\s+(?P<medium>journal|magazine)|entitled|"
    r"titled|(?P<named>book|article|novel|paper|report|study|journal|magazine)\s+"
    r"(?:called|named))\s+(?P<rest>[A-Z][^\n]*)"
)
WORD = re.compile(r"[\w'’&-]+|[:,]")


class Title(NamedTuple):
    text: str
    medium: str  # book, article, journal, magazine, study, paper, report or work

    @property
    def description(self) -> str:
        return describe(self.medium)


def describe(medium: str) -> str:
    """'title of a book', 'title of an article', ..."""
    return f"title of {'an' if medium[:1] in 'aeiou' else 'a'} {medium}"


def _medium_near(text: str, start: int, end: int) -> str:
    """The medium word nearest to text[start:end], else the fallback."""
    before = text[max(0, start - CONTEXT_CHARS) : start]
    after = text[end : end + CONTEXT_CHARS]
    near = [(len(before) - m.end(), m.group(1)) for m in MEDIUM.finditer(before)]
    near += [(m.start(), m.group(1)) for m in MEDIUM.finditer(after)]
    return MEDIA[min(near)[1].lower()] if near else FALLBACK


def _title_case(words: list[str]) -> bool:
    content = [w for w in words if w.isalpha() and w.lower() not in MINOR]
    return bool(content) and all(w[0].isupper() for w in content)


def _leading_title(rest: str) -> str:
    """The Title Case run at the start of `rest`, minor words allowed inside."""
    kept: list[str] = []
    for match in WORD.finditer(rest):
        word = match.group()
        if word == ",":
            break
        if word != ":" and not word[0].isupper() and word.lower() not in MINOR:
            break
        if len(kept) == MAX_CUED_WORDS:
            break
        kept.append(word)
        if rest[match.end() : match.end() + 1] in ".!?;)":
            break
    while kept and (kept[-1] == ":" or kept[-1].lower() in MINOR):
        kept.pop()
    if not kept:
        return ""
    # Back to the source's own spacing and punctuation.
    first, last = rest.find(kept[0]), 0
    for word in kept:
        last = rest.index(word, last) + len(word)
    return rest[first:last]


def detect_titles(text: str, doc: Doc | None = None) -> list[Title]:
    """Titles in order of first use, each once; `doc` adds spaCy WORK_OF_ART spans."""
    found: list[tuple[int, Title]] = []

    for match in OPENING.finditer(text):
        title = match.group("title").strip()
        if 1 <= len(title.split()) <= MAX_FRAGMENT_WORDS:
            medium = MEDIA[match.group("medium").lower()]
            found.append((match.start("title"), Title(title, medium)))

    for match in QUOTED.finditer(text):
        group = 1 if match.group(1) is not None else 2
        span = match.group(group).strip()
        words = span.split()
        if not MIN_QUOTED_WORDS <= len(words) <= MAX_QUOTED_WORDS:
            continue
        if span[-1] in ".,!?;":  # quoted speech ends inside its quotes
            continue
        medium = _medium_near(text, match.start(), match.end())
        cued = CUE.search(text[max(0, match.start() - 30) : match.start() + 1])
        if medium == FALLBACK and not cued and not _title_case(words):
            continue
        found.append((match.start(group), Title(span, medium)))

    for match in CUE.finditer(text):
        title = _leading_title(match.group("rest"))
        if not title:
            continue
        named = match.group("medium") or match.group("named")
        medium = (
            MEDIA[named.lower()]
            if named
            else _medium_near(text, match.start(), match.start("rest") + len(title))
        )
        found.append((match.start("rest"), Title(title, medium)))

    for ent in doc.ents if doc is not None else ():
        if ent.label_ == "WORK_OF_ART":
            span = ent.text.strip("\"“” ")
            if len(span.split()) >= 1:
                medium = _medium_near(text, ent.start_char, ent.end_char)
                found.append((ent.start_char, Title(span, medium)))

    # The first rule to name a title wins, also over a span overlapping it.
    kept: dict[str, tuple[int, Title]] = {}
    for start, title in found:
        key = title.text.casefold()
        if not any(key in other or other in key for other in kept):
            kept[key] = (start, title)
    return [title for _, title in sorted(kept.values(), key=lambda pair: pair[0])]
