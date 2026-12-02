"""Shortening of WordNet definitions into brief sense labels."""

# Function words that cannot end a gloss cut from a longer WordNet definition.
_DANGLING = frozenset("a an the of to in on at by for with from and or that which".split())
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
