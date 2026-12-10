"""Titles of works, page numbers and citations named in a source text.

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
# A page or a range of pages: 12, 45–48, 45-48, 12a.
PAGES = r"\d+[a-z]?(?:\s*[–—-]\s*\d+[a-z]?)?"
# (1990: 2), (2020: 14–16), (Smith, 2004: 7), (Smith and Lee 2004: 7)
CITATION = re.compile(
    r"\((?:[A-Z][\w'’-]+(?:\s+(?:and|&)\s+[A-Z][\w'’-]+|\s+et\s+al\.)?,?\s+)?"
    rf"(?:1[5-9]|20)\d\d[a-z]?\s*:\s*{PAGES}\)"
)
PAGE_WORD = r"(?:pp?\.|pages?\b)"
PAGE = re.compile(
    rf"\(\s*{PAGE_WORD}\s*{PAGES}\s*\)|\[\s*{PAGE_WORD}\s*{PAGES}\s*\]"
    rf"|(?<![\w.]){PAGE_WORD}\s*{PAGES}\b"
    r"|(?<![\w.])(?:vol|ch|fig)\.\s*\d+[a-z]?\b"
    r"|\b(?:volume|chapter|figure|table)\s+\d+[a-z]?\b",
    re.IGNORECASE,
)
# Media of the references above; describe() gives them their own wording.
REFERENCES = {"page": "page reference", "citation": "citation reference"}


class Title(NamedTuple):
    text: str
    medium: str  # book, article, journal, magazine, study, paper, report or work

    @property
    def description(self) -> str:
        return describe(self.medium)


def describe(medium: str) -> str:
    """'title of a book', 'title of an article', ..., or 'page reference'."""
    if medium in REFERENCES:
        return REFERENCES[medium]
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
    """Titles and references in order of first use, each once.

    `doc` adds spaCy WORK_OF_ART spans. Page numbers and citations come first, so
    "(p. 23)" is kept whole and a title never swallows one.
    """
    found: list[tuple[int, int, Title]] = []

    def add(start: int, title: Title) -> None:
        found.append((start, start + len(title.text), title))

    for match in CITATION.finditer(text):
        add(match.start(), Title(match.group(), "citation"))
    for match in PAGE.finditer(text):
        add(match.start(), Title(match.group(), "page"))

    for match in OPENING.finditer(text):
        title = match.group("title").strip()
        if 1 <= len(title.split()) <= MAX_FRAGMENT_WORDS:
            medium = MEDIA[match.group("medium").lower()]
            add(match.start("title"), Title(title, medium))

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
        add(match.start(group), Title(span, medium))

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
        add(match.start("rest"), Title(title, medium))

    for ent in doc.ents if doc is not None else ():
        if ent.label_ == "WORK_OF_ART":
            span = ent.text.strip("\"“” ")
            if len(span.split()) >= 1:
                medium = _medium_near(text, ent.start_char, ent.end_char)
                add(text.find(span, ent.start_char), Title(span, medium))

    # The first rule to name a span wins over a later one overlapping it; a title
    # also over the same words elsewhere, references being repeated verbatim.
    kept: dict[str, tuple[int, Title]] = {}
    spans: list[tuple[int, int]] = []
    for start, end, title in found:
        key = title.text.casefold()
        if key in kept or any(start < e and s < end for s, e in spans):
            continue
        if title.medium not in REFERENCES and any(
            key in other or other in key
            for other, (_, t) in kept.items()
            if t.medium not in REFERENCES
        ):
            continue
        kept[key] = (start, title)
        spans.append((start, end))
    return [title for _, title in sorted(kept.values(), key=lambda pair: pair[0])]
