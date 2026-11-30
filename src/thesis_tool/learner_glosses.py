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
