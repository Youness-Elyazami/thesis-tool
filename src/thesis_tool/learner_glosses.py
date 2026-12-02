"""Brief learner definitions, used when a model leaves out a requested gloss.

Keys are lowercase American lemmas with one dominant sense. Each definition is two
to five A1-A2 words with no negation, punctuation or final preposition, and is
inserted after "meaning", whatever the inflection of the word it follows.
"""

_ENTRIES = """
abandon: to leave behind
abundant: more than enough
accumulate: to get more and more
acquire: to get or learn
adequate: good enough
alleviate: to make less bad
ambiguous: having two possible meanings
ameliorate: to make something better
anticipate: to think something will happen
arbitrary: chosen by chance
coherent: easy to follow and clear
comprehend: to understand
comprehensive: including all the important things
consequently: so because of this
conspicuous: very easy to see
crucial: very important
deteriorate: to become worse
diminish: to become smaller
eliminate: to make something go away
emphasize: to show something is important
enhance: to make something better
ephemeral: living a very short time
exacerbate: to make something worse
facilitate: to make something easier
feasible: possible to do
fluctuate: to go up and down
give up: to stop trying
hinder: to make something difficult
imminent: going to happen very soon
inevitable: sure to happen
intricate: with many small parts
meticulous: very careful with details
mitigate: to make less bad
notwithstanding: even with this
obsolete: too old to use now
ostensible: seeming true but maybe wrong
pervasive: found almost everywhere
plausible: easy to believe
prevalent: very common
profound: very strong and serious
reluctant: slow to agree
resilient: quick to get well again
scrutinize: to look at very carefully
substantial: large in size or amount
subtle: small and hard to see
sympathize: to feel sad for someone
tedious: long and very boring
ubiquitous: found almost everywhere
undermine: to slowly make weaker
vulnerable: easy to hurt
yearn: to want very much
"""

LEARNER_GLOSSES: dict[str, str] = dict(
    line.split(": ", 1) for line in _ENTRIES.strip().splitlines()
)

# Function words that cannot end a gloss cut from a longer WordNet definition.
_DANGLING = frozenset("a an the of to in on at by for with from and or that which".split())
_PARTICLES = _DANGLING | {"up", "down", "out", "off", "over", "away", "back", "through"}
GLOSS_MIN_WORDS, GLOSS_MAX_WORDS = 3, 6


def short_definition(definition: str, limit: int = GLOSS_MAX_WORDS) -> str:
    """First clause of a WordNet definition, at most `limit` words, no leading article."""
    clause = definition.split(";")[0].replace(",", " ")
    words = clause.split("(")[0].split()
    if len(words) < GLOSS_MIN_WORDS:  # a bare head word: keep the parenthetical too
        words = clause.replace("(", " ").replace(")", " ").split()
    while words and words[0].lower() in {"a", "an", "the"}:
        words.pop(0)
    words = words[:limit]
    while words and words[-1].lower() in _DANGLING:
        words.pop()
    return " ".join(words)


def derive_gloss(definition: str, lemma: str = "") -> str | None:
    """A 3-6 word learner gloss from a disambiguated WordNet definition, if it fits.

    None if it would be too short, name the word itself or contain a negation.
    """
    gloss = short_definition(definition)
    words = gloss.lower().split()
    # Every word of a multi-word lexeme counts, bar its particle ("give up").
    named = {w for w in lemma.lower().split() if w not in _PARTICLES}
    if (
        len(words) < GLOSS_MIN_WORDS
        or named & set(words)
        or {"not", "no", "never", "without", "non"} & set(words)
    ):
        return None
    return gloss
