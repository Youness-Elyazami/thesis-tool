"""Shortening of WordNet definitions into brief, region-neutral sense labels."""

import re

# Function words that cannot end a gloss cut from a longer WordNet definition.
_DANGLING = frozenset("a an the of to in on at by for with from and or that which".split())
GLOSS_MIN_WORDS, GLOSS_MAX_WORDS = 3, 6

# WordNet 3.0 defines these senses from a US viewpoint; learners in Morocco, the UK and
# elsewhere read the words differently. Keyed by synset name.
NEUTRAL_DEFINITIONS = {
    "public_school.n.01": "a government-funded school open to all students (or, in the "
    "UK, a fee-paying independent school)",
    "senior_high_school.n.01": "a secondary school for students typically aged 14 to 18",
    "college.n.02": "an institution of higher education or specialized post-secondary "
    "school",
    "football.n.01": "a team sport played with a ball (association football/soccer or "
    "gridiron football depending on region)",
}
# "in the United States" closing a clause, or a bare "(in the U.S.)": dropped.
_US = r"in (?:the )?(?:United States(?: of America)?|U\.S\.(?:A\.)?|USA|US|America)"
US_QUALIFIER = re.compile(rf"\s*\({_US}\)|(?P<before>\S+),?\s+{_US}(?=\s*(?:[;.)]|$))")
# The qualifier is the point after these: "found in America", "illegal in the U.S.".
_BOUND = re.compile(
    r"(?i)\W*(?:\w+(?:ed|en)|born|grown|illegal|legal|regional|native|common|popular|rare|"
    r"known|lives?|grows?|occurs?|breeds?)\W*"
)
_SUPERLATIVE = re.compile(r"(?i)\b(?:\w+est|most|first|only)\b")


def short_definition(definition: str, limit: int = GLOSS_MAX_WORDS) -> str:
    """First clause of a WordNet definition, at most `limit` words, no leading article."""
    clause = strip_us_qualifiers(definition).split(";")[0].replace(",", " ")
    words = clause.split("(")[0].split()
    if len(words) < GLOSS_MIN_WORDS:  # a bare head word: keep the parenthetical too
        words = clause.replace("(", " ").replace(")", " ").split()
    while words and words[0].lower() in {"a", "an", "the"}:
        words.pop(0)
    words = words[:limit]
    while words and words[-1].lower() in _DANGLING:
        words.pop()
    return " ".join(words)


def strip_us_qualifiers(definition: str) -> str:
    """The definition without "in the United States"-style qualifiers, which tell a
    learner nothing about the word. A qualifier the clause depends on stays: "found
    in America", "(born in the United States)", "the largest lake in the U.S."
    Kept as written if nothing would remain."""

    def drop(match: re.Match, clause: str) -> str:
        before = match.group("before")
        if before is None:
            return ""
        if _BOUND.fullmatch(before) or _SUPERLATIVE.search(clause[: match.end("before")]):
            return match.group(0)
        return before

    clauses = [
        US_QUALIFIER.sub(lambda m, c=clause: drop(m, c), clause).strip()
        for clause in definition.split(";")
    ]
    return "; ".join(clauses) if all(clauses) else definition


def neutral_definition(synset) -> str:
    """A WordNet sense's definition for display and glosses, free of US-only framing."""
    if override := NEUTRAL_DEFINITIONS.get(synset.name()):
        return override
    return strip_us_qualifiers(synset.definition())
