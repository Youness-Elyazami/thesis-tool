"""Deterministic meaning checks: lost negation, lost caution and changed numbers.

None of these calls the model. Each compares a source sentence with the rewritten
sentence (or the two halves of a split sentence) that the sentence matcher pairs it
with, so a paraphrase elsewhere in the text cannot hide a loss and a raw count
difference is never reported as one. They rank attempts and warn the researcher;
they are never sent to the model as retry feedback.
"""

import re
from collections.abc import Callable
from typing import NamedTuple

from spacy.tokens import Span, Token

MIN_MATCH_WORDS = 2  # shared content words before a sentence match beats position
OPEN_CLASS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
LIGHT_VERBS = frozenset({"be", "have", "do"})

NEGATION = re.compile(
    r"(?i)\b(?:not|never|no|without|none|nobody|nothing|nowhere|neither|nor|cannot)\b"
    r"|n['\u2019]t\b"
)
# Words that keep a negated meaning in a rewrite although NEGATION does not count
# them: "never" -> "rarely" weakens, but does not reverse, the statement.
NEGATIVE_ADVERBS = frozenset({"rarely", "seldom", "hardly", "barely", "scarcely"})

# Epistemic grounding (hedges and modals). maybe is the accepted plain equivalent.
CAUTION_MODALS = frozenset({"may", "might", "could"})
SUBJECTS = frozenset({"nsubj", "nsubjpass"})
CAUTION_WORDS = frozenset(
    {"perhaps", "possibly", "probably", "likely", "unlikely", "maybe"}
)
CAUTION_PHRASES = re.compile(
    r"(?i)\bit(?:\s+is|['\u2019]s)\s+possible\b"
    r"|\b(?:am|is|are|was|were)\s+not\s+sure\b|\b(?:isn|aren|wasn|weren)['\u2019]t\s+sure\b"
)

# Numbers: digits (7,500 / 7500 / 3.5 / 1990s / 5th) and the number words below.
DIGITS = re.compile(
    r"(?<![A-Za-z]-)(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:s|st|nd|rd|th)?(?!\w)"
)
UNITS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
# "one" counts only before a scale word: alone it is mostly a pronoun ("no one").
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_UNIT = "|".join(sorted(UNITS, key=len, reverse=True))
NUMBER_WORDS = re.compile(
    rf"(?i)\b(?:({_UNIT})(?:[-\s]({_UNIT}))?|(one|a))\b(?:\s+({'|'.join(SCALES)})\b)?"
)
SCALE_AFTER = re.compile(r"\s+(" + "|".join(SCALES) + r")\b", re.IGNORECASE)
# Author-year citations "(Smith, 2010)", "(Smith et al., 2010, p. 4)", bare "(2010)",
# numbered references "[12]" and page references "p. 23": not facts of the text.
CITATION = re.compile(
    r"\([^()]*\b(?:1[5-9]|20)\d{2}[a-z]?\b[^()]*\)|\[\d+(?:[,–-]\s*\d+)*\]"
    r"|\bpp?\.\s*\d+(?:[–-]\d+)?"
)


# The kinds of loss, in the order they rank attempts and are warned about.
LOSS_KINDS = ("negation", "numbers", "caution")


class Loss(NamedTuple):
    kind: str  # "negation", "caution" or "numbers"
    source: str  # the source sentence, or the changed numbers
    rewrite: str  # the matched rewritten sentence(s)

    def quoted(self) -> str:
        return f"“{self.source}” → “{self.rewrite}”"


def content_lemmas(tokens) -> set[str]:
    """Lemmas of the content words among `tokens`."""
    return {t.lemma_.lower() for t in tokens if t.is_alpha and not t.is_stop}


def meaning_lemmas(tokens) -> set[str]:
    """Lemmas of the open-class words, for matching sentences in the meaning checks.

    Unlike content_lemmas, words on spaCy's stop list count when they are nouns,
    verbs, adjectives, adverbs or numbers: "did not last" shares "last" with its
    rewrite. On the 100 saved stress pairs this cut lost-negation flags from 50
    texts to 38.
    """
    return {
        t.lemma_.lower()
        for t in tokens
        if t.pos_ in OPEN_CLASS and t.lemma_.lower() not in LIGHT_VERBS
    }


def match_window(
    wanted: set[str], contents: list[set[str]], index: int, total: int
) -> tuple[int, int]:
    """The rewritten sentence(s), first to last, that carry source sentence `index`.

    The sentence sharing most content words wins if it shares at least
    MIN_MATCH_WORDS: a paraphrase may share none ("species thrive" -> "animals grow
    very well") and one shared word is often chance ("land"), so otherwise the
    sentence at the source sentence's relative position. When the rewrite has more
    sentences than the source (`total`) and the match is weak, or a neighbour carries
    the rest of the source sentence, the neighbour joins the window: the rewrite
    split the sentence in two.
    """
    count = len(contents)
    expected = index / max(total - 1, 1) * (count - 1)

    def rank(i: int) -> tuple[int, float]:
        shared = len(wanted & contents[i])
        return (shared if shared >= MIN_MATCH_WORDS else 0, -abs(i - expected))

    best = max(range(count), key=rank)
    first = end = best
    if count > total:
        weak = len(wanted & contents[best]) < MIN_MATCH_WORDS
        rest = wanted - contents[best]
        if best + 1 < count and (weak or len(rest & contents[best + 1]) >= MIN_MATCH_WORDS):
            end = best + 1
        elif best > 0 and len(rest & contents[best - 1]) >= MIN_MATCH_WORDS:
            first = best - 1
    return first, end


def _subject_after(token: Token) -> bool:
    """An inverted modal, as in the request "May I leave early?"."""
    return any(
        child.dep_ in ("nsubj", "expl") and child.i > token.i for child in token.head.children
    )


def _past_clause(token: Token) -> bool:
    """A past-tense verb with its own subject ("he was young", "that had been").

    The subject rule skips verbs spaCy mistags as past tense ("inked and pressed").
    """
    verb = token.head if token.dep_ in ("aux", "auxpass") else token
    return token.tag_ == "VBD" and any(c.dep_ in SUBJECTS for c in verb.children)


def _is_caution(token: Token) -> bool:
    """A hedge or epistemic modal; never the month May, permission may or past ability could.

    may: permission when inverted ("May I ...?") or with the subject "you" and a main
    verb other than be/have ("You may leave now").
    could: past ability when negated ("could not find") or when a past-tense verb with
    its own subject sits in the same clause ("When he was young, he could swim"); "could have" is always
    caution.
    """
    word = token.lower_
    if word in CAUTION_WORDS:
        return True
    if word not in CAUTION_MODALS or token.tag_ != "MD":
        return False
    head = token.head
    follows_have = any(
        c.lemma_ == "have" and c.dep_ == "aux" and c.i > token.i for c in head.children
    )
    if word == "may":
        subjects = {c.lower_ for c in head.children if c.dep_ == "nsubj"}
        return not (
            _subject_after(token) or ("you" in subjects and head.lemma_ not in ("be", "have"))
        )
    if word == "could" and not follows_have:
        negated = any(c.dep_ == "neg" for c in head.children)
        past = any(_past_clause(t) for t in head.subtree)
        return not (negated or past)
    return True


def caution_in(sentence: Span) -> bool:
    return any(map(_is_caution, sentence)) or bool(CAUTION_PHRASES.search(sentence.text))


def negation_in(sentence: Span) -> bool:
    return bool(NEGATION.search(sentence.text)) or any(
        t.lower_ in NEGATIVE_ADVERBS for t in sentence
    )


def _source_negated(sentence: Span) -> bool:
    return bool(NEGATION.search(sentence.text))


def sentence_losses(
    source: list[Span],
    rewrite: list[Span],
    kind: str,
    marked: Callable[[Span], bool],
    kept: Callable[[Span], bool],
) -> list[Loss]:
    """Source sentences `marked` whose matched rewrite window is not `kept`."""
    if not rewrite:
        return []
    contents = [meaning_lemmas(s) for s in rewrite]
    losses = []
    for index, sentence in enumerate(source):
        if not marked(sentence):
            continue
        first, end = match_window(meaning_lemmas(sentence), contents, index, len(source))
        window = rewrite[first : end + 1]
        if not any(map(kept, window)):
            losses.append(
                Loss(kind, sentence.text.strip(), " ".join(s.text.strip() for s in window))
            )
    return losses


def lost_negations(source: list[Span], rewrite: list[Span]) -> list[Loss]:
    """A negated source sentence whose rewrite says it without any negation.

    An extra negation ("rarely" -> "does not") is no loss: the source sentence holds
    none. A reduced count within one sentence (two negations to one) is not flagged.
    """
    return sentence_losses(source, rewrite, "negation", _source_negated, negation_in)


def lost_cautions(source: list[Span], rewrite: list[Span]) -> list[Loss]:
    """A hedged source sentence ("may have vanished") stated as fact in the rewrite."""
    return sentence_losses(source, rewrite, "caution", caution_in, caution_in)


def _strip_references(text: str, titles: list[str]) -> str:
    for title in titles:
        text = text.replace(title, " ")
    return CITATION.sub(" ", text)


def numbers_in(text: str, titles: list[str] = ()) -> set[str]:
    """Every number of a text as a plain value: "7,500" and "7500" -> "7500",
    "three" -> "3", "2.5 million" -> "2500000", "1990-2000" -> "1990" and "2000".
    Protected titles and citations are skipped."""
    text = _strip_references(text, titles)
    found: set[str] = set()
    taken: list[tuple[int, int]] = []
    for match in DIGITS.finditer(text):
        whole, decimal = match.group(1).replace(",", ""), match.group(2) or ""
        value: float = float(whole + decimal)
        end = match.end()
        if scale := SCALE_AFTER.match(text, end):
            value *= SCALES[scale.group(1).lower()]
            end = scale.end()
        found.add(_plain(value))
        taken.append((match.start(), end))
    for match in NUMBER_WORDS.finditer(text):
        unit, extra, one, scale = match.groups()
        if (one and not scale) or any(a <= match.start() < b for a, b in taken):
            continue
        value = UNITS[unit.lower()] + (UNITS[extra.lower()] if extra else 0) if unit else 1
        found.add(_plain(value * (SCALES[scale.lower()] if scale else 1)))
    return found


def _plain(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def number_changes(source: str, rewrite: str, titles: list[str] = ()) -> list[Loss]:
    """Numbers the rewrite lost and numbers it added, as one Loss each."""
    before, after = numbers_in(source, titles), numbers_in(rewrite, titles)
    changes = []
    if lost := sorted(before - after, key=float):
        changes.append(Loss("numbers", f"lost {', '.join(lost)}", ""))
    if added := sorted(after - before, key=float):
        changes.append(Loss("numbers", f"added {', '.join(added)}", ""))
    return changes
