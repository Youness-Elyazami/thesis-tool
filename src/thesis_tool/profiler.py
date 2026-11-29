"""Offline lexical profiler: baseline coverage and i+1 target words."""

from functools import lru_cache

import spacy
from cefrpy import CEFRAnalyzer, CEFRLevel
from pydantic import BaseModel
from wordfreq import zipf_frequency

BASELINES = ("A1", "A2", "B1", "B2", "C1")

# Content-word POS -> base Penn tag used for the cefrpy lookup of a lemma.
CONTENT_POS = {"NOUN": "NN", "VERB": "VB", "ADJ": "JJ", "ADV": "RB"}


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


def infer_level_from_zipf(zipf: float) -> CEFRLevel:
    """Level for a word cefrpy lacks: the upper level of its frequency band."""
    if zipf >= 5.0:
        return CEFRLevel.A2
    if zipf >= 4.0:
        return CEFRLevel.B2
    return CEFRLevel.C2


def _percentage(part: int, whole: int) -> float:
    return round(part / whole * 100, 2) if whole else 0.0


class LexicalProfiler:
    def __init__(self) -> None:
        self._nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner"])
        self._cefr = CEFRAnalyzer()

    def lookup(self, lemma: str, pos: str) -> tuple[CEFRLevel, float, bool]:
        """Return (level, Zipf frequency, is_inferred) for a lowercase lemma."""
        zipf = zipf_frequency(lemma, "en")
        level = self._cefr.get_word_pos_level_CEFR(
            lemma, CONTENT_POS[pos], avg_level_not_found_pos=True
        )
        if level is None:
            return infer_level_from_zipf(zipf), zipf, True
        return level, zipf, False

    def profile(self, text: str, baseline: str) -> ProfileResult:
        if baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
        baseline_level = CEFRLevel.from_str(baseline)
        target_level = CEFRLevel(baseline_level.value + 1)

        total = content = covered = at_target = 0
        targets: dict[str, TargetWord] = {}
        for token in self._nlp(text):
            if token.is_space or token.is_punct:
                continue
            total += 1
            if (
                token.pos_ not in CONTENT_POS
                or token.is_stop
                or token.like_url
                or token.like_email
                or any(char.isdigit() for char in token.text)
            ):
                continue
            content += 1

            lemma = token.lemma_.lower()
            level, zipf, is_inferred = self.lookup(lemma, token.pos_)
            if level <= baseline_level:
                covered += 1
            if level != target_level:
                continue
            at_target += 1

            word = targets.setdefault(
                lemma,
                TargetWord(
                    lemma=lemma,
                    surface_forms=[],
                    pos=token.pos_,
                    cefr_level=level.name,
                    zipf_score=zipf,
                    is_inferred=is_inferred,
                ),
            )
            if token.lower_ not in word.surface_forms:
                word.surface_forms.append(token.lower_)

        return ProfileResult(
            total_tokens=total,
            content_tokens=content,
            baseline_coverage_pct=_percentage(covered, content),
            i_plus_1_density_pct=_percentage(at_target, content),
            target_words=sorted(
                targets.values(), key=lambda w: (-w.zipf_score, w.lemma)
            ),
        )


@lru_cache(maxsize=1)
def get_profiler() -> LexicalProfiler:
    """Shared instance, so models load once per process."""
    return LexicalProfiler()
