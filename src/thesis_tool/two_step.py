"""Rehaul Stage 1b, under test: source -> common base with easier words -> an A2
version and an A2+ version, both made from the same saved base.

Not used by STAT: only scripts/run_two_step.py calls it, so STAT's prompts and
results are unchanged. Every step works one paragraph at a time, with one model
call per paragraph, so no text can move between paragraphs. A final paragraph
depends on at most 3 model attempts: 2 for the base and 1 for the version.

There is no copy check (staying close to the source is intended) and nothing
asks for an explanation. Each call has STAT's Stage 0 time limit.
"""

import json
from collections.abc import Iterable

from .adapter import (
    REWRITE_SYSTEM_PROMPT,
    Adapter,
    CallTimedOut,
    InvalidModelOutput,
    Rewrite,
    TimeLimitReached,
    _join,
    _split_paragraphs,
    word_count,
)
from .meaning_checks import numbers_in
from .profiler import LexicalProfiler

BASE_ATTEMPTS = 2  # attempts for each base paragraph; each version has 1
BASE_LEVEL = "A2"  # hard words are counted against A2 in the base
VERSION_LEVELS = {
    "A2": (
        "One idea per sentence, about 8 to 10 words. When you split a sentence, keep "
        "the link visible with So, But, Because of this, Then or Also."
    ),
    "A2+": (
        "Join closely related ideas with because, so, if, when, who or that. No "
        "sentence over 20 words."
    ),
}
INVALID = "Your previous reply was not valid JSON. Return adapted_text."


def _keep_line(kept: Iterable[str]) -> str:
    kept = list(kept)
    return f"Keep these words exactly: {', '.join(kept)}.\n" if kept else ""


def base_prompt(paragraph: str, kept: Iterable[str]) -> str:
    """Attempt 1 of the base: vocabulary only, with no request about sentences."""
    return (
        "Replace hard words with easier words for an A2 learner. Keep every fact, "
        "example, reason and number, in the same order. Add nothing.\n"
        f"{_keep_line(kept)}"
        "Replace a hard word only with an easier word or short phrase that means the "
        "same. If there is none, keep the hard word.\n"
        "Never replace a specific word with a general one such as place, thing, stuff, "
        "way or bad.\n"
        f"<source>{paragraph}</source>"
    )


def version_prompt(paragraph: str, level: str, kept: Iterable[str]) -> str:
    """One attempt at the A2 or A2+ version of one base paragraph."""
    return (
        f"Rewrite this text for an {level} learner. Use the same words as the text. "
        f"{VERSION_LEVELS[level]} Leave nothing out and add nothing.\n"
        f"{_keep_line(kept)}"
        f"<source>{paragraph}</source>"
    )


def found_words(profiler: LexicalProfiler, text: str, words: Iterable[str]) -> list[str]:
    """The words, as listed, that occur in the text, matched by lemma."""
    tokens = profiler.tokens(text)
    return [word for word in words if profiler.occurrences(word, tokens)]


def names_numbers_lost(profiler: LexicalProfiler, source: str, text: str) -> list[str]:
    """Names (as the profiler finds them) and numbers of the source missing from text."""
    plain = " ".join(text.split()).casefold()
    names = [n for n in profiler.diagnose(source).proper_nouns
             if " ".join(n.split()).casefold() not in plain]  # fmt: skip
    return names + sorted(numbers_in(source) - numbers_in(text))


def _flat(text: str) -> str:
    """One paragraph: a blank line inside a reply cannot start a new one."""
    return " ".join(text.split())


class TwoStep:
    def __init__(self, adapter: Adapter, model: str) -> None:
        self.adapter = adapter
        self.model = model
        self.profiler = adapter._profiler

    # --- checks used to decide on the second base attempt ---

    def hard_words(self, text: str, source: str, kept: list[str]) -> dict[str, str]:
        """Words above A2 that are neither target nor KEEP words, nor names."""
        return self.adapter.above_target(source, text, kept, BASE_LEVEL)

    def missing(self, source: str, text: str, kept: list[str]) -> list[str]:
        """Target and KEEP words, names and numbers of the source missing from text."""
        tokens = self.profiler.tokens(text)
        lost = [w for w in kept if not self.profiler.occurrences(w, tokens)]
        return lost + names_numbers_lost(self.profiler, source, text)

    def _source_sentence(self, source: str, item: str) -> str:
        """The source sentence that holds a missing item, as its original wording."""
        for sentence in (s.text for s in self.adapter._sentences(source)):
            tokens = self.profiler.tokens(sentence)
            if (
                item.casefold() in sentence.casefold()
                or item in numbers_in(sentence)
                or self.profiler.occurrences(item, tokens)
            ):
                return sentence
        return item

    def _correction(self, source: str, hard: dict[str, str], missing: list[str]) -> str:
        parts = []
        if hard:
            parts.append(
                f"These words are still hard for an A2 learner: {', '.join(hard)}. "
                "Replace each with an easier word or short phrase that means the "
                "same; if there is none, keep it."
            )
        if missing:
            quoted = "; ".join(
                f"“{item}” (original: “{self._source_sentence(source, item)}”)"
                for item in missing
            )
            parts.append(f"These are missing, so put each back: {quoted}.")
        return "Correct your text. " + " ".join(parts) + " Return the whole text."

    # --- model access ---

    def _call(self, prompt: str, words: int, history: list[dict] = ()) -> dict:
        """One model call; the attempt record says how it ended."""
        first = len(self.adapter._calls)
        record: dict = {"prompt": prompt, "draft_shown": bool(history)}
        try:
            reply = self.adapter._ask(
                REWRITE_SYSTEM_PROMPT, prompt, Rewrite, words, self.model, list(history)
            )
            record["text"] = _flat(reply.adapted_text)
        except (CallTimedOut, TimeLimitReached):
            record["timed_out"] = True
        except InvalidModelOutput:
            record["invalid"] = True
        calls = self.adapter._calls[first:]
        if calls and "reply" in calls[-1]:
            record["reply"] = calls[-1].pop("reply")
        record["calls"] = calls
        return record

    def _start(self) -> None:
        self.adapter._run.calls = []
        self.adapter._run.deadline = None  # only the per-call limits apply
        self.adapter._prepare(self.model)

    # --- the two steps ---

    def base(self, text: str, targets: Iterable[str], keep: Iterable[str]) -> dict:
        """The common base: easier words, paragraph by paragraph, at most 2 attempts.

        A second attempt is made only if hard words remain that are not target or
        KEEP words, or a target word, KEEP word, name or number is missing. It shows
        the model its own draft. Code keeps the attempt with fewer missing items,
        then fewer hard words; on a tie, the first. A paragraph with no usable
        reply keeps its source wording and is counted as failed.
        """
        self._start()
        paragraphs, breaks = _split_paragraphs(text)
        out = []
        for source in paragraphs:
            kept = found_words(self.profiler, source, [*targets, *keep])
            prompt = base_prompt(source, kept)
            attempts = [self._call(prompt, word_count(source))]
            first = attempts[0]
            if "text" in first:
                first["hard"] = self.hard_words(first["text"], source, kept)
                first["missing"] = self.missing(source, first["text"], kept)
                if first["hard"] or first["missing"]:
                    draft = json.dumps({"adapted_text": first["text"]}, ensure_ascii=False)
                    history = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": draft},
                    ]
                    message = self._correction(source, first["hard"], first["missing"])
                    attempts.append(self._call(message, word_count(source), history))
            else:
                retry = prompt + ("\n" + INVALID if first.get("invalid") else "")
                attempts.append(self._call(retry, word_count(source)))
            for attempt in attempts[1:]:
                if "text" in attempt:
                    attempt["hard"] = self.hard_words(attempt["text"], source, kept)
                    attempt["missing"] = self.missing(source, attempt["text"], kept)
            usable = [(i, a) for i, a in enumerate(attempts, 1) if "text" in a]
            chosen = min(
                usable, key=lambda pair: (len(pair[1]["missing"]), len(pair[1]["hard"]), pair[0])
            )[0] if usable else None  # fmt: skip
            out.append({
                "source": source, "kept": kept, "attempts": attempts, "chosen": chosen,
                "text": attempts[chosen - 1]["text"] if chosen else source,
            })  # fmt: skip
        return {
            "text": _join([p["text"] for p in out], breaks),
            "paragraphs": out,
            "failed_paragraphs": sum(p["chosen"] is None for p in out),
            "model_load": getattr(self.adapter._run, "load", {}),
        }

    def version(
        self, base: str, level: str, targets: Iterable[str], keep: Iterable[str]
    ) -> dict:
        """The A2 or A2+ version of a saved base: one attempt per paragraph, never
        retried. A paragraph with no usable reply keeps its base wording and is
        counted as failed."""
        self._start()
        paragraphs, breaks = _split_paragraphs(base)
        out = []
        for paragraph in paragraphs:
            kept = found_words(self.profiler, paragraph, [*targets, *keep])
            attempt = self._call(version_prompt(paragraph, level, kept), word_count(paragraph))
            out.append({
                "base": paragraph, "kept": kept, "attempts": [attempt],
                "text": attempt.get("text", paragraph), "failed": "text" not in attempt,
            })  # fmt: skip
        return {
            "level": level,
            "text": _join([p["text"] for p in out], breaks),
            "paragraphs": out,
            "failed_paragraphs": sum(p["failed"] for p in out),
            "model_load": getattr(self.adapter._run, "load", {}),
        }
