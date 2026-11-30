"""Offline text profiler: CEFR diagnosis, baseline coverage and i+1 target words."""

import math
import re
from collections.abc import Iterable
from functools import lru_cache

import spacy
from cefrpy import CEFRAnalyzer, CEFRLevel
from pydantic import BaseModel
from spacy.tokens import Doc, Token
from wordfreq import zipf_frequency

# "X+" sits halfway between X and the next level. Index i is score 1.0 + i / 2.
GRANULAR_LEVELS = (
    "A1", "A1+", "A2", "A2+", "B1", "B1+", "B2", "B2+", "C1", "C1+", "C2",
)

# Content-word POS -> base Penn tag used for the cefrpy lookup of a lemma.
CONTENT_POS = {"NOUN": "NN", "VERB": "VB", "ADJ": "JJ", "ADV": "RB"}

# Content lemmas rarer than this are jargon candidates. CEFR level is ignored so
# that proficiency and domain register stay separate dimensions.
JARGON_ZIPF = 3.5

# spaCy (ClearNLP) dependency labels.
CLAUSE_DEPS = {"mark", "advcl", "relcl", "ccomp", "xcomp"}
PASSIVE_DEPS = {"nsubjpass", "csubjpass", "auxpass"}
NOMINAL_MODIFIER_DEPS = {
    "amod", "compound", "poss", "prep", "relcl", "acl", "appos", "nmod",
}
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
CAPTURED_BREAK = re.compile(f"({PARAGRAPH_BREAK.pattern})")
# Only meaningful inside a paragraph, where no blank line can occur.
LINE_WRAP = re.compile(r"\s*\n\s*")
# After one of these characters English capitalises any word, name or not.
CAPITALISERS = frozenset(".!?:\"'([“‘—–")

# Composite weighting; the syntactic score gets the remainder. The weights and
# scoring anchors are heuristics, not validated against a graded corpus.
LEXICAL_WEIGHT = 0.6

# The weighted score underrates texts above A1, so it is shifted up by half a CEFR
# band, phased in from the A1 ceiling (no shift) over SHIFT_RAMP points.
CALIBRATION_SHIFT = 0.5
SHIFT_START = 1.25
SHIFT_RAMP = 1.0

# British -> American spelling. Closed stem lists, because open suffix rules would
# also rewrite "four", "more" or "acre".
SPELLING_RULES = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"anaes", "anes"),
        (r"paed", "ped"),
        (r"haem", "hem"),
        (r"aemi", "emi"),
        (r"^oestr", "estr"),
        (r"oedema", "edema"),
        (r"oesophag", "esophag"),
        (r"foet", "fet"),
        (r"rrhoea", "rrhea"),
        (r"gynaec", "gynec"),
        (r"faec", "fec"),
        (r"aetio", "etio"),
        (r"palaeo", "paleo"),
        (r"coeliac", "celiac"),
        (r"caesarean", "cesarean"),
        (r"manoeuvre(?=s?$)", "maneuver"),
        (r"manoeuvr", "maneuver"),
        (
            r"(arm|ard|behavi|cand|clam|col|enam|endeav|fav|ferv|flav|harb|hon|hum|"
            r"lab|misdemean|neighb|od|parl|ranc|rig|rum|sav|savi|splend|succ|tum|"
            r"val|vap|vig)our",
            r"\1or",
        ),
        (r"(calib|cent|fib|lit|lust|meag|met|sab|sepulch|somb|spect|theat)re(s?)$",
         r"\1er\2"),
        (r"centr(?=ed$|ing$)", "center"),
        (
            r"(cancel|counsel|fuel|label|level|marvel|model|quarrel|signal|travel)"
            r"l(?=ed|ing|er|or)",
            r"\1",
        ),
        (r"jewellery", "jewelry"),
        (r"^(enrol|fulfil|instil|distil)(?=(ment)?s?$)", r"\1l"),
        (r"^(skil|wil)ful", r"\1lful"),
        (r"^programme(?=s?$)", "program"),
        (r"^(defen|offen|licen|preten)ce(?=s?$)", r"\1se"),
        (r"^grey(?=(s|er|est|ish|ing|ed)?$)", "gray"),
        (r"^tyre(?=s?$)", "tire"),
        (r"^pyjama", "pajama"),
        (r"^aluminium$", "aluminum"),
        (r"^mould", "mold"),
        (r"^plough", "plow"),
    )
)
ISE_SUFFIX = re.compile(
    r"(?<=[a-z]{2})(is|ys)(?=(e|ed|es|er|ers|ing|ation|ations|able)$)"
)
# Words whose "-ize" lookalike is a different, more frequent word.
NOT_IZE = {"assise", "baise", "brise", "prise", "prised", "prises", "prising"}


class TargetWord(BaseModel):
    lemma: str
    surface_forms: list[str]
    pos: str
    cefr_level: str
    zipf_score: float
    is_inferred: bool


class ProfileResult(BaseModel):
    total_tokens: int
    content_tokens: int
    baseline_coverage_pct: float
    i_plus_1_density_pct: float
    target_words: list[TargetWord]


class LexicalMetrics(BaseModel):
    content_lemmas: int  # unique (lemma, POS) pairs
    cefr_distribution: dict[str, int]
    cefr_distribution_pct: dict[str, float]
    cefr_examples: dict[str, list[str]]  # unique lemmas per band, sorted
    mean_zipf: float
    jargon_candidates: list[TargetWord]  # rarest first


class SyntacticMetrics(BaseModel):
    sentence_count: int
    mean_sentence_length: float
    clauses_per_sentence: float
    mean_tree_depth: float
    passives_per_sentence: float
    complex_nominal_ratio: float  # share of head nouns that carry a modifier


class TextDiagnosis(BaseModel):
    total_tokens: int
    content_tokens: int
    lexical: LexicalMetrics
    syntactic: SyntacticMetrics
    # Scores run from 1.0 (A1) to 6.0 (C2); all None when the text has no words.
    lexical_score: float | None
    syntactic_score: float | None
    composite_score: float | None
    overall_level: str | None
    reasoning: str | None  # why the text is at this level


def _is_word(token: Token) -> bool:
    return not (token.is_space or token.is_punct)


def _is_content(token: Token) -> bool:
    return not (
        token.pos_ not in CONTENT_POS
        or token.is_stop
        or token.like_url
        or token.like_email
        or any(char.isdigit() for char in token.text)
    )


def _opens_clause(token: Token) -> bool:
    """Whether the word's position alone would explain a capital letter."""
    if token.is_sent_start or not token.i:
        return True
    previous = token.nbor(-1)
    return previous.is_space or previous.text[-1] in CAPITALISERS


def _add_form(
    words: dict[str, TargetWord],
    lemma: str,
    token: Token,
    rating: tuple[CEFRLevel, float, bool],
) -> None:
    """Record a surface form; the first occurrence of a lemma fixes its entry."""
    if (word := words.get(lemma)) is None:
        level, zipf, is_inferred = rating
        word = words[lemma] = TargetWord(
            lemma=lemma,
            surface_forms=[],
            pos=token.pos_,
            cefr_level=level.name,
            zipf_score=zipf,
            is_inferred=is_inferred,
        )
    if token.lower_ not in word.surface_forms:
        word.surface_forms.append(token.lower_)


def _syntactic_metrics(sentences: list[list[Token]]) -> SyntacticMetrics:
    """Metrics over sentences given as their non-empty lists of word tokens."""
    lengths = [len(words) for words in sentences]
    depths = [
        max(1 + sum(1 for _ in token.ancestors) for token in words)
        for words in sentences
    ]
    # A clause is identified by its verb: a "mark" points to it via its head, so
    # "because ... wanted" (mark + advcl) counts once.
    clauses = [
        len(
            {
                t.head.i if t.dep_ == "mark" else t.i
                for t in words
                if t.dep_ in CLAUSE_DEPS
            }
        )
        for words in sentences
    ]
    passives = [
        len({t.head.i for t in words if t.dep_ in PASSIVE_DEPS})
        for words in sentences
    ]
    nominals = [
        any(child.dep_ in NOMINAL_MODIFIER_DEPS for child in token.children)
        for words in sentences
        for token in words
        if token.pos_ == "NOUN" and token.dep_ != "compound"
    ]
    return SyntacticMetrics(
        sentence_count=len(sentences),
        mean_sentence_length=_mean(lengths),
        clauses_per_sentence=_mean(clauses),
        mean_tree_depth=_mean(depths),
        passives_per_sentence=_mean(passives),
        complex_nominal_ratio=_mean(nominals),
    )


def _scale(value: float, easiest: float, hardest: float) -> float:
    """Map a metric linearly onto 1.0..6.0, clipped; `hardest` may be the smaller."""
    share = (value - easiest) / (hardest - easiest)
    return 1.0 + 5.0 * min(max(share, 0.0), 1.0)


def _lexical_score(lexical: LexicalMetrics) -> float:
    if not lexical.content_lemmas:
        return 1.0
    mean_level = sum(
        CEFRLevel.from_str(name).value * count
        for name, count in lexical.cefr_distribution.items()
    ) / lexical.content_lemmas
    return round(
        0.7 * _scale(mean_level, 1.2, 3.8)
        + 0.3 * _scale(lexical.mean_zipf, 5.6, 3.6),
        2,
    )


def _syntactic_score(syntax: SyntacticMetrics) -> float:
    return round(
        0.35 * _scale(syntax.mean_sentence_length, 5, 30)
        + 0.25 * _scale(syntax.clauses_per_sentence, 0, 3)
        + 0.25 * _scale(syntax.mean_tree_depth, 3, 9)
        + 0.10 * _scale(syntax.complex_nominal_ratio, 0.1, 0.8)
        + 0.05 * _scale(syntax.passives_per_sentence, 0, 0.6),
        2,
    )


def calibrate_composite(weighted: float) -> float:
    """Calibrated composite for a weighted lexical + syntactic score, capped at 6.0."""
    phase = min(max((weighted - SHIFT_START) / SHIFT_RAMP, 0.0), 1.0)
    return min(weighted + CALIBRATION_SHIFT * phase, 6.0)


def unwrap_lines(text: str) -> str:
    """Join hard-wrapped lines (as copied from a PDF); blank lines stay as breaks."""
    parts = CAPTURED_BREAK.split(text.replace("\r\n", "\n"))
    parts[::2] = [LINE_WRAP.sub(" ", paragraph) for paragraph in parts[::2]]
    return "".join(parts)


@lru_cache(maxsize=4096)  # keyword matching asks about the same tokens repeatedly
def american_spelling(word: str) -> str:
    """American form of a lowercase British spelling; other words are unchanged."""
    for pattern, replacement in SPELLING_RULES:
        word = pattern.sub(replacement, word)
    if word in NOT_IZE:
        return word
    ize = ISE_SUFFIX.sub(lambda match: match[1][0] + "z", word)
    # "surprise" and "exercise" are American too: take "-ize" only if it is commoner.
    if ize != word and zipf_frequency(ize, "en") > zipf_frequency(word, "en"):
        return ize
    return word


def infer_level_from_zipf(zipf: float) -> CEFRLevel:
    """Level for a word cefrpy lacks: the upper level of its frequency band."""
    if zipf >= 5.0:
        return CEFRLevel.A2
    if zipf >= 4.0:
        return CEFRLevel.B2
    return CEFRLevel.C2


def level_from_score(score: float) -> str:
    """Nearest granular level for a score on the 1.0 (A1) to 6.0 (C2) scale."""
    step = math.floor((score - 1.0) * 2 + 0.5)
    return GRANULAR_LEVELS[min(max(step, 0), len(GRANULAR_LEVELS) - 1)]


def _level_step(level: str) -> int:
    if level not in GRANULAR_LEVELS:
        raise ValueError(f"level must be one of {GRANULAR_LEVELS}, got {level!r}")
    return GRANULAR_LEVELS.index(level)


def resolve_target_level(
    detected_level: str, selected_level: str | None, i_plus_1: bool
) -> str:
    """Level to adapt to: the selected (else detected) level, one step up if i+1."""
    step = _level_step(detected_level)
    if selected_level is not None:
        step = _level_step(selected_level)
    if i_plus_1:
        step = min(step + 1, len(GRANULAR_LEVELS) - 1)
    return GRANULAR_LEVELS[step]


def _percentage(part: int, whole: int) -> float:
    return round(part / whole * 100, 2) if whole else 0.0


def _explain_level(
    lexical: LexicalMetrics,
    syntax: SyntacticMetrics,
    lexical_score: float,
    syntactic_score: float,
    composite: float,
    level: str,
) -> str:
    """Deterministic account of the lexical and syntactic evidence for a level."""
    if total := lexical.content_lemmas:
        counts = lexical.cefr_distribution
        low, mid, high = (
            f"{sum(counts[band] for band in bands) / total:.0%}"
            for bands in (("A1", "A2"), ("B1",), ("B2", "C1", "C2"))
        )
        words = (
            f"Of {total} distinct content words, {low} are A1–A2, {mid} B1 and "
            f"{high} B2–C2"
        )
    else:
        words = "No content words were rated"
    return (
        f"{words} (lexical score {lexical_score} of 6). Sentences average "
        f"{syntax.mean_sentence_length} words with {syntax.clauses_per_sentence} "
        f"subordinate clauses per sentence (syntactic score {syntactic_score} of 6). "
        f"The composite score of {composite} places the text at {level}."
    )


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


class LexicalProfiler:
    def __init__(self) -> None:
        self._nlp = spacy.load("en_core_web_sm", exclude=["ner"])
        self._cefr = CEFRAnalyzer()

    def lookup(self, lemma: str, pos: str) -> tuple[CEFRLevel, float, bool]:
        """Return (level, Zipf frequency, is_inferred) for a lowercase lemma.

        British spellings are rated by their American form, falling back to the
        spelling as written. Zipf frequency is always that of the written lemma.
        """
        zipf = zipf_frequency(lemma, "en")
        for form in dict.fromkeys((american_spelling(lemma), lemma)):
            level = self._cefr.get_word_pos_level_CEFR(
                form, CONTENT_POS[pos], avg_level_not_found_pos=True
            )
            if level is not None:
                return level, zipf, False
        return infer_level_from_zipf(zipf), zipf, True

    def parse(self, text: str) -> Doc:
        """Tagged and lemmatised document, from the shared spaCy pipeline."""
        return self._nlp(text)

    def tokens(self, text: str) -> list[Token]:
        """Parsed tokens without spaces and hyphens, as keyword matching sees them."""
        return [
            token
            for token in self.parse(text)
            if not (token.is_space or token.text == "-")
        ]

    def occurrences(self, keyword: str, tokens: list[Token]) -> list[list[Token]]:
        """Contiguous matches of a keyword, allowing inflection and hyphenation."""

        def forms(token: Token) -> set[str]:
            found = {token.lower_, token.lemma_.lower()}
            # The lemmatiser leaves plurals tagged PROPN (often sentence-initial).
            if token.pos_ == "PROPN" and token.lower_.endswith("s"):
                found.add(token.lower_[:-1])
            return {american_spelling(form) for form in found}

        wanted = [forms(token) for token in self.tokens(keyword)]
        size = len(wanted)
        if not size:
            return []
        windows = (tokens[i : i + size] for i in range(len(tokens) - size + 1))
        return [
            window
            for window in windows
            if all(forms(token) & want for token, want in zip(window, wanted))
        ]

    def words_above(
        self,
        text: str,
        target: str,
        keywords: Iterable[str] = (),
        names_from: str = "",
    ) -> dict[str, str]:
        """Content lemmas rated above the target's band, as lemma -> level.

        Listed in order of first use. Exempt are the `keywords`, proper nouns, and
        capitalised words that also occur capitalised inside a sentence, in `text`
        or in `names_from`: spaCy tags adjectives such as "Nordic" as ADJ.
        """
        step = _level_step(target)  # rejects an unknown level
        ceiling = CEFRLevel.from_str(GRANULAR_LEVELS[step].removesuffix("+"))
        paragraphs = [
            self.tokens(paragraph)
            for paragraph in PARAGRAPH_BREAK.split(unwrap_lines(text))
        ]
        names = {
            token.lower_
            for tokens in (*paragraphs, self.tokens(unwrap_lines(names_from)))
            for token in tokens
            if token.text[0].isupper() and not _opens_clause(token)
        }
        keywords = list(keywords)
        above: dict[str, CEFRLevel] = {}
        for tokens in paragraphs:
            protected = {
                token.i
                for keyword in keywords
                for window in self.occurrences(keyword, tokens)
                for token in window
            }
            for token in tokens:
                if (
                    token.i in protected
                    or not _is_content(token)  # PROPN is not a content tag
                    or (token.text[0].isupper() and token.lower_ in names)
                ):
                    continue
                lemma = token.lemma_.lower()
                level = self.lookup(lemma, token.pos_)[0]
                if level > above.get(lemma, ceiling):
                    above[lemma] = level
        return {lemma: level.name for lemma, level in above.items()}

    def profile(self, text: str, baseline: str) -> ProfileResult:
        if baseline not in GRANULAR_LEVELS:
            raise ValueError(
                f"baseline must be one of {GRANULAR_LEVELS}, got {baseline!r}"
            )
        # Words are rated in whole levels, so "X+" covers and targets like "X".
        baseline_level = CEFRLevel.from_str(baseline.removesuffix("+"))
        target_value = baseline_level.value + 1  # no word matches above C2

        total = content = covered = at_target = 0
        targets: dict[str, TargetWord] = {}
        for token in self._nlp(unwrap_lines(text), disable=["parser"]):
            if not _is_word(token):
                continue
            total += 1
            if not _is_content(token):
                continue
            content += 1

            lemma = token.lemma_.lower()
            rating = self.lookup(lemma, token.pos_)
            level = rating[0]
            if level <= baseline_level:
                covered += 1
            if level.value == target_value:
                at_target += 1
                _add_form(targets, lemma, token, rating)

        return ProfileResult(
            total_tokens=total,
            content_tokens=content,
            baseline_coverage_pct=_percentage(covered, content),
            i_plus_1_density_pct=_percentage(at_target, content),
            target_words=sorted(
                targets.values(), key=lambda w: (-w.zipf_score, w.lemma)
            ),
        )

    def diagnose(self, text: str) -> TextDiagnosis:
        # Parse paragraphs separately so unpunctuated headings stay own sentences.
        sentences = [
            words
            for doc in self._nlp.pipe(PARAGRAPH_BREAK.split(unwrap_lines(text)))
            for sent in doc.sents
            if (words := [token for token in sent if _is_word(token)])
        ]
        tokens = [token for words in sentences for token in words]
        content = [token for token in tokens if _is_content(token)]
        lexical = self._lexical_metrics(content)
        syntactic = _syntactic_metrics(sentences)
        lexical_score = syntactic_score = composite = level = reasoning = None
        if tokens:
            lexical_score = _lexical_score(lexical)
            syntactic_score = _syntactic_score(syntactic)
            weighted = (
                LEXICAL_WEIGHT * lexical_score
                + (1 - LEXICAL_WEIGHT) * syntactic_score
            )
            composite = round(calibrate_composite(weighted), 2)
            level = level_from_score(composite)
            reasoning = _explain_level(
                lexical, syntactic, lexical_score, syntactic_score, composite, level
            )
        return TextDiagnosis(
            total_tokens=len(tokens),
            content_tokens=len(content),
            lexical=lexical,
            syntactic=syntactic,
            lexical_score=lexical_score,
            syntactic_score=syntactic_score,
            composite_score=composite,
            overall_level=level,
            reasoning=reasoning,
        )

    def _lexical_metrics(self, content: list[Token]) -> LexicalMetrics:
        # One lookup per (lemma, POS), however often the pair occurs.
        seen: dict[tuple[str, str], tuple[CEFRLevel, float, bool]] = {}
        jargon: dict[str, TargetWord] = {}
        for token in content:
            lemma = token.lemma_.lower()
            key = lemma, token.pos_
            if (rating := seen.get(key)) is None:
                rating = seen[key] = self.lookup(*key)
            if rating[1] < JARGON_ZIPF:
                _add_form(jargon, lemma, token, rating)

        distribution = {level.name: 0 for level in CEFRLevel}
        examples: dict[str, set[str]] = {level.name: set() for level in CEFRLevel}
        for (lemma, _), (level, _, _) in seen.items():
            distribution[level.name] += 1
            examples[level.name].add(lemma)
        return LexicalMetrics(
            content_lemmas=len(seen),
            cefr_distribution=distribution,
            cefr_distribution_pct={
                name: _percentage(count, len(seen))
                for name, count in distribution.items()
            },
            cefr_examples={name: sorted(found) for name, found in examples.items()},
            mean_zipf=_mean([zipf for _, zipf, _ in seen.values()]),
            jargon_candidates=sorted(
                jargon.values(), key=lambda w: (w.zipf_score, w.lemma)
            ),
        )


@lru_cache(maxsize=1)
def get_profiler() -> LexicalProfiler:
    """Shared instance, so models load once per process."""
    return LexicalProfiler()
