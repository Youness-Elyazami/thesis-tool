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

# "not" directly before "only", "just" or "merely" adds, it does not negate ("not only
# high but rising"): that one token is skipped, never the sentence, so a real negation
# beside it still counts. Shared by the count and both sentence checks.
NEGATION = re.compile(
    r"(?i)\b(?:not(?!\s+(?:only|just|merely)\b)|never|no|without|none|nobody|nothing"
    r"|nowhere|neither|nor|cannot)\b|n['\u2019]t\b"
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

# Numbers: digits (7,500 / 7500 / 3.5 / 1990s / 5th), digit fractions (2/3) and the
# number words below.
DIGITS = re.compile(
    r"(?<![A-Za-z]-)(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:s|st|nd|rd|th)?(?!\w)"
)
DIGIT_FRACTION = re.compile(r"(?<![\w./])(\d{1,2})/(\d{1,2})(?![\w/])")
SMALL = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}  # fmt: skip
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
# Words that multiply the number before them; "hundred" is read inside a group.
# "a dozen" is 12; the indefinite "dozens" is not read.
MULTIPLIERS = {**{k: v for k, v in SCALES.items() if k != "hundred"}, "dozen": 12}
# Denominators after a smaller numerator: "two thirds" is 2/3, never 2, but "two
# halves" is a count. "a third" is 1/3 only before "of" or "and" ("a third of them");
# "a third option" is an ordinal. "half" alone is not read.
FRACTIONS = {
    "half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4,
    "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6,
    "seventh": 7, "sevenths": 7, "eighth": 8, "eighths": 8, "ninth": 9, "ninths": 9,
    "tenth": 10, "tenths": 10,
}  # fmt: skip
WORD = re.compile(r"[A-Za-z]+")
JOINER = re.compile(r"\s+|\s*-\s*")  # what may stand between the words of one number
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


def split_window(
    wanted: set[str], contents: list[set[str]], index: int, total: int
) -> tuple[int, int]:
    """`match_window`, widened by the sentence before it for a split sentence.

    When the rewrite has more sentences than the source and the sentence before the
    window shares at least MIN_MATCH_WORDS of the source words the window lacks, it
    is the first half of the split ("... is never eaten. This happens because ..."),
    so it joins the window. Used by the meaning checks only; sentence repair keeps
    `match_window` unchanged.
    """
    first, end = match_window(wanted, contents, index, total)
    if len(contents) > total and first > 0:
        rest = wanted.difference(*contents[first : end + 1])
        if len(rest & contents[first - 1]) >= MIN_MATCH_WORDS:
            first -= 1
    return first, end


class SentencePair(NamedTuple):
    source: str | None  # None: a rewritten sentence with no clear match in the source
    rewrite: tuple[str, ...]
    weak: bool = False  # matched by position only, sharing too few words


def sentence_pairs(source: list[Span], rewrite: list[Span]) -> list[SentencePair]:
    """Each source sentence beside the rewritten sentence(s) the meaning checks match
    it with (`split_window`), in source order, for the reviewer to read side by side.

    Every rewritten sentence appears: one that no window holds gets its own pair with
    no source sentence, placed before the first source sentence matched after it.
    """
    contents = [meaning_lemmas(s) for s in rewrite]
    windows = [
        split_window(meaning_lemmas(s), contents, i, len(source)) if rewrite else (0, -1)
        for i, s in enumerate(source)
    ]
    held = {j for first, end in windows for j in range(first, end + 1)}
    loose = [j for j in range(len(rewrite)) if j not in held]
    pairs = []
    for sentence, (first, end) in zip(source, windows):
        while loose and loose[0] < first:
            pairs.append(SentencePair(None, (rewrite[loose.pop(0)].text.strip(),)))
        window = rewrite[first : end + 1]
        shared = meaning_lemmas(sentence) & set().union(*contents[first : end + 1])
        pairs.append(SentencePair(
            sentence.text.strip(),
            tuple(s.text.strip() for s in window),
            weak=bool(window) and len(shared) < MIN_MATCH_WORDS,
        ))  # fmt: skip
    pairs += [SentencePair(None, (rewrite[j].text.strip(),)) for j in loose]
    return pairs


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
        first, end = split_window(meaning_lemmas(sentence), contents, index, len(source))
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


def added_ending(source: list[Span], rewrite: list[Span]) -> str | None:
    """The rewrite's last sentence if it shares no open-class lemma with the source.

    A cue for the reviewer only, never a Loss: it does not rank attempts or trigger a
    retry. It misses an invented ending that reuses a source word, and invented
    sentences elsewhere; a last sentence with no open-class word is never flagged.
    """
    if not rewrite or not (words := meaning_lemmas(rewrite[-1])):
        return None
    if words & set().union(*map(meaning_lemmas, source)):
        return None
    return rewrite[-1].text.strip()


def lost_cautions(source: list[Span], rewrite: list[Span]) -> list[Loss]:
    """A hedged source sentence ("may have vanished") stated as fact in the rewrite."""
    return sentence_losses(source, rewrite, "caution", caution_in, caution_in)


def _strip_references(text: str, titles: list[str]) -> str:
    for title in titles:
        text = text.replace(title, " ")
    return CITATION.sub(" ", text)


class _NumberWords:
    """Reads the number words of a text, one whole number at a time.

    A number is a run of words separated only by spaces or a hyphen: "three hundred
    and fifty" is 350, "one and a half billion" 1,500,000,000, "half a million"
    500,000, "two dozen" 24, "two thirds" the fraction 2/3. Two adjacent words are
    added only as tens and unit ("twenty-five"); two numbers of 10 to 99 in a row are
    a year said in two parts ("nineteen twenty-eight" is 1928). "one" alone is mostly
    a pronoun ("no one"), so it counts only as part of a longer number.
    """

    def __init__(self, text: str) -> None:
        matches = list(WORD.finditer(text))
        self.words = [m[0].lower() for m in matches]
        self.starts = [m.start() for m in matches]
        self.joined = [False] + [
            bool(JOINER.fullmatch(text[a.end() : b.start()]))
            for a, b in zip(matches, matches[1:])
        ]

    def at(self, i: int, first: bool = False) -> str:
        """Word i if it continues the current number (or starts one), else ""."""
        if i < len(self.words) and (first or self.joined[i]):
            return self.words[i]
        return ""

    def and_a_half(self, j: int) -> bool:
        return [self.at(j), self.at(j + 1), self.at(j + 2)] == ["and", "a", "half"]

    def below_hundred(self, i: int, first: bool = False) -> tuple[int, int] | None:
        word = self.at(i, first)
        if word in SMALL:
            return SMALL[word], i + 1
        if word in TENS:
            unit = SMALL.get(self.at(i + 1), 10)
            return (TENS[word] + unit, i + 2) if unit < 10 else (TENS[word], i + 1)
        return None

    def group(self, i: int, first: bool = False) -> tuple[int, int, bool] | None:
        """A number up to 999 as (value, next index, whether it has "hundred")."""
        if self.at(i, first) in ("a", "an") and self.at(i + 1) == "hundred":
            part = 1, i + 1
        elif (part := self.below_hundred(i, first)) is None:
            return None
        value, j = part
        if value >= 20 or self.at(j) != "hundred":
            return value, j, False
        value, j = value * 100, j + 1
        k = j + (self.at(j) == "and")
        if rest := self.below_hundred(k):
            value, j = value + rest[0], rest[1]
        return value, j, True

    def scaled(self, value: float, j: int) -> tuple[float, int]:
        """`value` times the scale words that follow, with later groups added."""
        total = 0.0
        while (scale := self.at(j)) in MULTIPLIERS:
            total, value, j = total + value * MULTIPLIERS[scale], 0, j + 1
            if self.and_a_half(j):
                return total + MULTIPLIERS[scale] / 2, j + 3  # "one billion and a half"
            if scale == "dozen":
                break
            k = j + (self.at(j) == "and")
            if (part := self.group(k)) is None:
                break
            value, j, _ = part
        return total + value, j

    def read(self, i: int) -> tuple[float | str, int] | None:
        """The number starting at word i as (value, next index), or None."""
        word, after = self.words[i], self.at(i + 1)
        if word in ("a", "an") and after in MULTIPLIERS:
            return self.scaled(1, i + 1)
        if word == "half" and after in ("a", "an") and self.at(i + 2) in MULTIPLIERS:
            return self.scaled(0.5, i + 2)
        if word in ("a", "an") and FRACTIONS.get(after, 2) > 2 and self.at(i + 2) in ("of", "and"):
            return f"1/{FRACTIONS[after]}", i + 2
        if (part := self.group(i, first=True)) is None:
            return None
        value, j, hundred = part
        if j == i + 1 and value < FRACTIONS.get(self.at(j), 0):
            return f"{value}/{FRACTIONS[self.at(j)]}", j + 1
        if self.and_a_half(j):
            return self.scaled(value + 0.5, j + 3)
        year = None if hundred or value < 10 else self.below_hundred(j)
        if year and year[0] >= 10:
            return value * 100 + year[0], year[1]
        if word == "one" and j == i + 1 and self.at(j) not in MULTIPLIERS:
            return None
        return self.scaled(value, j)


def numbers_in(text: str, titles: list[str] = ()) -> set[str]:
    """Every number of a text as a plain value: "7,500" and "7500" -> "7500",
    "three" -> "3", "2.5 million" -> "2500000", "1990-2000" -> "1990" and "2000",
    "two thirds" and "2/3" -> "2/3". Protected titles and citations are skipped."""
    text = _strip_references(text, titles)
    found: set[str] = set()
    taken: list[tuple[int, int]] = []
    for match in DIGIT_FRACTION.finditer(text):
        found.add(f"{int(match[1])}/{int(match[2])}")
        taken.append(match.span())
    for match in DIGITS.finditer(text):
        if any(a <= match.start() < b for a, b in taken):
            continue
        whole, decimal = match.group(1).replace(",", ""), match.group(2) or ""
        value: float = float(whole + decimal)
        end = match.end()
        if scale := SCALE_AFTER.match(text, end):
            value *= SCALES[scale.group(1).lower()]
            end = scale.end()
        found.add(_plain(value))
        taken.append((match.start(), end))
    words = _NumberWords(text)
    i = 0
    while i < len(words.words):
        number = None
        if not any(a <= words.starts[i] < b for a, b in taken):
            number = words.read(i)
        if number is None:
            i += 1
            continue
        value, i = number
        found.add(value if isinstance(value, str) else _plain(value))
    return found


def _plain(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def _size(value: str) -> float:
    """Numeric size of a plain value, fractions included, for sorting."""
    top, _, bottom = value.partition("/")
    return float(top) / float(bottom or 1)


def number_changes(source: str, rewrite: str, titles: list[str] = ()) -> list[Loss]:
    """Numbers the rewrite lost and numbers it added, as one Loss each."""
    before, after = numbers_in(source, titles), numbers_in(rewrite, titles)
    changes = []
    if lost := sorted(before - after, key=_size):
        changes.append(Loss("numbers", f"lost {', '.join(lost)}", ""))
    if added := sorted(after - before, key=_size):
        changes.append(Loss("numbers", f"added {', '.join(added)}", ""))
    return changes
