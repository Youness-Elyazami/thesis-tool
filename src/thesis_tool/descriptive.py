"""Descriptive text measures reported beside the CEFR composite; none of them enters it.

Lexical diversity (MATTR-50, MTLD), surface overlap between neighbouring sentences,
vocabulary recycling, connectives as a surface sign of clause linkage, two lexical
sophistication measures and target-word exposure (input exposure). All are offline
and deterministic.

A word is any spaCy token that is not a space or punctuation, and lemmas are
lowercase. Paragraphs are split before sentences, as in `LexicalProfiler.diagnose`.
The protected target words are left out of the diversity and sophistication measures,
because STAT must keep them: every occurrence is removed, inflected forms included,
with the matching used for keyword survival (`LexicalProfiler.occurrences`), and a
multi-word target only as a whole phrase. Each of those measures is also kept with
the targets included (suffix `_full`) for comparison with external tools, which read
whole texts. Overlap, repetition, connectives and exposure counts use the whole text.
"""

from collections import Counter
from collections.abc import Iterable

from spacy.tokens import Token
from wordfreq import zipf_frequency

from thesis_tool.profiler import (
    ADVANCED_BANDS,
    LexicalProfiler,
    advanced_pct,
    connective_matches,
    doc_tokens,
    rated_lemma,
    word_sentences,
)

MATTR_WINDOW = 50
# MTLD (McCarthy & Jarvis's measure as in TAALED's main "mtld" value): a factor ends
# when its type-token ratio falls below the threshold and it has at least the minimum
# length. Reference only: unstable in texts under about 300 words.
MTLD_THRESHOLD = 0.72
MTLD_MIN_FACTOR = 10
# Content lemma for the diversity and overlap measures: proper nouns included.
CONTENT_INCL_NAMES_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})

# One subtype per connective in profiler.CONNECTIVES. "since" and "while" have a time
# and a cause or contrast reading, so they are "ambiguous"; they still count in the
# totals. "if" and "unless" (condition) and "so that" (purpose) are grouped with cause.
CONNECTIVE_TYPES = {
    "additive": (
        "also", "and", "for example", "for instance", "furthermore", "in addition",
        "moreover", "or",
    ),
    "contrast": (
        "although", "but", "even though", "however", "in contrast", "instead",
        "nevertheless", "on the other hand", "though", "whereas", "yet",
    ),
    "cause": (
        "as a result", "because", "consequently", "if", "so", "so that", "therefore",
        "thus", "unless",
    ),
    "time": ("after", "before", "meanwhile", "then", "until", "when"),
    "ambiguous": ("since", "while"),
}  # fmt: skip
CONNECTIVE_TYPE = {word: kind for kind, words in CONNECTIVE_TYPES.items() for word in words}
NOT_COUNTED_WITHOUT_AND_OR = frozenset({"and", "or"})

# Measures that leave the target words out, each also stored with them as `_full`.
WITH_FULL = (
    "mattr50_all", "mattr50_content", "mtld", "b2_c2_token_pct", "mean_zipf_content",
    "zipf_unlisted",
)  # fmt: skip
WHOLE_TEXT = (
    "adjacent_content_overlap", "repeated_content_pct", "connectives_per_100",
    "connectives_no_and_or_per_100",
    *(f"connectives_{kind}_per_100" for kind in CONNECTIVE_TYPES),
)  # fmt: skip
# Every key that `describe` returns; the study log stores each with a "source_" or
# "adapted_" prefix.
MEASURES = (
    *(name for base in WITH_FULL for name in (base, f"{base}_full")),
    *WHOLE_TEXT,
    "lexical_score_excl_targets", "advanced_pct_excl_targets",
    "target_occurrences", "target_counts",
)  # fmt: skip

COUNTS = frozenset({"zipf_unlisted", "zipf_unlisted_full", "target_occurrences"})


def column_type(name: str) -> str:
    """SQLite type of a measure's study-log column; every one is nullable."""
    if name == "target_counts":
        return "TEXT"  # JSON object: keyword -> occurrences
    return "INTEGER" if name in COUNTS else "REAL"


def is_content_incl_names(token: Token) -> bool:
    """A noun, proper noun, verb, adjective or adverb that is not a spaCy stop word.

    Unlike `profiler._is_content`, which rates vocabulary and so leaves names out,
    this counts proper nouns: names carry the topic from sentence to sentence.
    """
    return token.pos_ in CONTENT_INCL_NAMES_POS and not token.is_stop


def mattr(items: list[str], window: int = MATTR_WINDOW) -> float | None:
    """Mean type-token ratio over every `window`-item moving window; None if shorter."""
    if len(items) < window:
        return None
    counts = Counter(items[:window])
    total = len(counts)
    for start in range(1, len(items) - window + 1):
        leaving, entering = items[start - 1], items[start + window - 1]
        counts[leaving] -= 1
        if not counts[leaving]:
            del counts[leaving]
        counts[entering] += 1
        total += len(counts)
    return round(total / (window * (len(items) - window + 1)), 4)


def _mtld_factors(items: list[str]) -> tuple[float, int]:
    """(factor count, items) of one pass; the last, partial factor counts in part."""
    factors, start, types = 0.0, 0, set()
    for index, item in enumerate(items):
        types.add(item)
        length = index - start + 1
        if len(types) / length < MTLD_THRESHOLD and length >= MTLD_MIN_FACTOR:
            factors, start, types = factors + 1, index + 1, set()
    if rest := len(items) - start:
        factors += (1 - len(types) / rest) / (1 - MTLD_THRESHOLD)
    return factors, len(items)


def mtld(items: list[str]) -> float | None:
    """Mean length of all factors from a forward and a backward pass, partial last
    factors counted in proportion; None without items or without a factor."""
    forward, backward = _mtld_factors(items), _mtld_factors(items[::-1])
    factors = forward[0] + backward[0]
    return round((forward[1] + backward[1]) / factors, 2) if factors else None


def adjacent_overlap(sentences: list[set[str]]) -> float | None:
    """Shared content-lemma types of neighbouring sentences over the second sentence's
    types, both summed over every pair; None with fewer than two such sentences."""
    pairs = list(zip(sentences, sentences[1:]))
    shared = sum(len(first & second) for first, second in pairs)
    second = sum(len(second) for _, second in pairs)
    return round(shared / second, 4) if second else None


def repeated_pct(lemmas: list[str]) -> float | None:
    """Percentage of tokens whose lemma occurs more than once (vocabulary recycling)."""
    if not lemmas:
        return None
    counts = Counter(lemmas)
    return round(sum(counts[lemma] > 1 for lemma in lemmas) / len(lemmas) * 100, 2)


def _per_100(count: int, words: int) -> float | None:
    return round(count / words * 100, 2) if words else None


def keyword_counts(
    profiler: LexicalProfiler, text: str, keywords: Iterable[str]
) -> dict[str, int]:
    """Occurrences of each protected keyword, matched as for keyword survival."""
    tokens = profiler.tokens(text)
    return {keyword: len(profiler.occurrences(keyword, tokens)) for keyword in keywords}


def exposure_differences(
    without: dict[str, int] | None, with_: dict[str, int] | None
) -> list[str]:
    """Keywords whose count differs between the two texts of a pair, as readable
    lines; empty when either text has no counts."""
    if not without or not with_:
        return []
    return [
        f"“{keyword}” {without[keyword]}× without i+1, {with_[keyword]}× i+1"
        for keyword in sorted(without.keys() & with_.keys())
        if without[keyword] != with_[keyword]
    ]


def token_level(profiler: LexicalProfiler, token: Token) -> str:
    """CEFR level of a rated word, by its lemma or, for "data" and the other forms
    of Session 2 (`profiler.FORM_RATED`), as written."""
    return profiler.lookup(rated_lemma(token), token.pos_)[0].name


def _words(
    profiler: LexicalProfiler, text: str, keywords: Iterable[str]
) -> tuple[list[list[Token]], set[tuple[int, int]]]:
    """The text's sentences as word tokens, and the keys of the target-word tokens."""
    docs = profiler.paragraphs(text)
    hidden = {
        (id(doc), token.i)
        for doc in docs
        for keyword in keywords
        for window in profiler.occurrences(keyword, doc_tokens(doc))
        for token in window
    }
    return word_sentences(docs), hidden


def _key(token: Token) -> tuple[int, int]:
    return id(token.doc), token.i


def kept_lemmas(profiler: LexicalProfiler, text: str, keywords: Iterable[str]) -> list[str]:
    """Lowercase lemmas of every word that is not a target word, in order."""
    sentences, hidden = _words(profiler, text, keywords)
    return [t.lemma_.lower() for words in sentences for t in words if _key(t) not in hidden]


def _without_targets(words: list[Token], skip: set[tuple[int, int]]) -> list[Token]:
    return [token for token in words if _key(token) not in skip]


def describe(profiler: LexicalProfiler, text: str, keywords: list[str]) -> dict:
    """Every descriptive measure of one text, keyed as in MEASURES."""
    sentences, hidden = _words(profiler, text, keywords)
    every = [token for words in sentences for token in words]
    # Rated words are chosen on the whole text, so a name stays a name.
    every_rated = profiler.rated_words(every)
    measures: dict = {}
    for suffix, skip in (("", hidden), ("_full", set())):
        words = _without_targets(every, skip)
        lemmas = [token.lemma_.lower() for token in words]
        content = [lemma for token, lemma in zip(words, lemmas) if is_content_incl_names(token)]
        rated = _without_targets(every_rated, skip)
        levels = [token_level(profiler, token) for token in rated]
        zipfs = [zipf_frequency(token.lower_, "en") for token in rated]
        listed = [zipf for zipf in zipfs if zipf > 0]
        measures |= {
            f"mattr50_all{suffix}": mattr(lemmas),
            f"mattr50_content{suffix}": mattr(content),
            f"mtld{suffix}": mtld(lemmas),
            f"b2_c2_token_pct{suffix}": (
                round(sum(level in ADVANCED_BANDS for level in levels) / len(levels) * 100, 2)
                if levels
                else None
            ),
            f"mean_zipf_content{suffix}": round(sum(listed) / len(listed), 3) if listed else None,
            f"zipf_unlisted{suffix}": len(zipfs) - len(listed) if rated else None,
        }
    found = connective_matches(sentences)
    measures |= {
        "adjacent_content_overlap": adjacent_overlap(
            [{t.lemma_.lower() for t in words if is_content_incl_names(t)} for words in sentences]
        ),
        "repeated_content_pct": repeated_pct(
            [t.lemma_.lower() for t in every if is_content_incl_names(t)]
        ),
        "connectives_per_100": _per_100(len(found), len(every)),
        "connectives_no_and_or_per_100": _per_100(
            sum(match not in NOT_COUNTED_WITHOUT_AND_OR for match in found), len(every)
        ),
        **{
            f"connectives_{kind}_per_100": _per_100(
                sum(CONNECTIVE_TYPE[match] == kind for match in found), len(every)
            )
            for kind in CONNECTIVE_TYPES
        },
    }
    floor = profiler.diagnose(profiler.without_keywords(text, keywords))
    counts = keyword_counts(profiler, text, keywords)
    return measures | {
        "lexical_score_excl_targets": floor.lexical_score,
        "advanced_pct_excl_targets": (
            round(advanced_pct(floor), 2) if floor.lexical.content_lemmas else None
        ),
        "target_occurrences": sum(counts.values()),
        "target_counts": counts,
    }


def prefixed(prefix: str, measures: dict) -> dict:
    """Measures as study-log columns: "source_mattr50_all", "adapted_mtld", ..."""
    return {f"{prefix}_{name}": value for name, value in measures.items()}
