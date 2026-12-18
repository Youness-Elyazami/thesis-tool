"""Offline text profiler: CEFR diagnosis, baseline coverage and i+1 target words."""

import json
import math
import re
import sys
import threading
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import spacy
from cefrpy import CEFRAnalyzer, CEFRLevel
from pydantic import BaseModel
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, Token
from spacy.util import filter_spans
from wordfreq import zipf_frequency

from thesis_tool import use_bundled_nltk_data
from thesis_tool.learner_glosses import neutral_definition, short_definition
from thesis_tool.proper_nouns import extended_names, place_names

# "X+" sits halfway between X and the next level. Index i is score 1.0 + i / 2.
GRANULAR_LEVELS = (
    "A1", "A1+", "A2", "A2+", "B1", "B1+", "B2", "B2+", "C1", "C1+", "C2",
)

# Content-word POS -> base Penn tag used for the cefrpy lookup of a lemma.
CONTENT_POS = {"NOUN": "NN", "VERB": "VB", "ADJ": "JJ", "ADV": "RB"}
ADVANCED_BANDS = ("B2", "C1", "C2")

# Content lemmas rarer than this are jargon candidates. CEFR level is ignored so
# that proficiency and domain register stay separate dimensions.
JARGON_ZIPF = 3.5

# From this Zipf frequency a word that cefrpy lacks, or rates C2, is everyday usage.
EVERYDAY_ZIPF = 4.5
# Informal everyday words that wordfreq counts below that threshold.
EVERYDAY_WORDS = {"anytime": CEFRLevel.B1, "combo": CEFRLevel.B1}

# Written forms that spaCy lemmatises to a different word or a non-word that is at
# least ten times rarer (data -> datum, C2; species -> specie, "coins"; taxes -> taxis;
# diabetes -> diabete). They are rated, counted and listed as written, so "data" is
# B2. Found by auditing the 100 stress sources (scripts/measurement_change.py audit);
# methodology_rationale.md, S2-3, gives the criteria. Levels still come from cefrpy.
FORM_RATED = frozenset(
    {"data", "diabetes", "mathematics", "politics", "relies", "species", "taxes"}
)

# Version of the measurement (lemma rules, word ratings, composite). Raise it with
# any change to how a text is scored. Texts measured with different versions are
# never paired or pooled. Rows logged before Session 2 (18 December 2026) store none.
MEASUREMENT_VERSION = 2

# NLTK corpora, bundled in data/nltk_data; STAT also runs without them.
CORPORA = ("wordnet", "names")
WORDNET_LOCK = threading.Lock()  # the reader shares file handles between threads
WORDNET_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
# Vocabulary depth: a word is polysemous from this many WordNet senses in its POS, and
# a use is secondary when the resolved sense is not among the commonest (SemCor order).
POLYSEMY_MIN_SYNSETS = 3
SECONDARY_RANK = 2
POSSESSIVES = {"'s", "’s", "'", "’"}
WINDOW = 4  # words either side of a target that can steer its sense
CLAUSE_BREAKS = {",", ";", ":", ".", "!", "?", "—", "–", "(", ")"}
# Dependents that are arguments or modifiers of the target's own clause, not adjuncts.
LOCAL_DEPS = {
    "nsubj", "nsubjpass", "csubj", "dobj", "obj", "iobj", "pobj", "prep", "advmod", "amod",
    "compound", "acomp", "attr", "npadvmod", "agent", "dative", "prt", "oprd", "xcomp",
    "nmod",
}  # fmt: skip
CLAUSE_MATES = {"conj", "xcomp", "advcl"}  # comma-free verbs that share the clause
PRIOR_WEIGHT = 0.5  # one overlapping word outweighs the SemCor prior of a rare sense
# Multi-word lexemes: contiguous WordNet lemmas of 2-5 words, plus phrasal verbs.
MWE_LENGTHS = range(2, 6)
WORDNET_POS_NAMES = {"n": "NOUN", "v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV"}
# Common fixed expressions that WordNet 3.0 lacks ("without a trace"), with their
# source and licence: phrase as written -> (WordNet POS, definition for the screen).
FIXED_EXPRESSIONS = {
    entry["phrase"]: (entry["pos"], entry["definition"])
    for entry in json.loads(
        (Path(__file__).resolve().parent / "data" / "fixed_expressions.json").read_text(
            encoding="utf-8"
        )
    )["expressions"]
}
# WordNet lexicographer files of nouns a learner can picture: people, foods, objects.
CONCRETE_LEXNAMES = {
    "noun.person", "noun.food", "noun.artifact", "noun.animal", "noun.plant",
    "noun.object", "noun.substance", "noun.body",
}  # fmt: skip
# A two-word compound is literal when both words are everyday (to B1) and its gloss names them.
COMPOSITIONAL_MAX_LEVEL = CEFRLevel.B1
# Text right after an item that explains it: "(", a dash, "meaning", "such as", "i.e.", "e.g.".
CUE_AFTER = re.compile(r"(?i)\s*(?:[(—–]|,?\s*(?:meaning|such as|i\.e\.|e\.g\.)(?!\w))")
# ", <1-6 word definitional phrase>" right after an item: an appositive explanation.
APPOSITIVE_AFTER = re.compile(r"\s*,\s*(\w[\w'’-]*(?:\s+[\w'’-]+){0,5})\s*(?=[,.;:!?]|$)")
# A comma segment opening with one of these continues the sentence; it is no gloss.
NOT_GLOSS_OPENERS = frozenset(
    "after also although and as because before but he however if i it nor since so "
    "she then there they this though unless until we when where whereas which while "
    "who yet you".split()
)
HINT_SENSES = 3 # synonym hints come from a word's commonest senses
HINT_MIN_ZIPF = 4.0  # rarer synonyms would not help a learner

# NGSL and NAWL word families, one per line, in ngsl.csv and nawl.csv.
WORDLIST_DIR = Path(__file__).resolve().parent / "wordlists"
WORDLIST_SEPARATOR = re.compile(r"[,;\s]+")

# Marks entities found by STAT's own patterns, as opposed to the statistical model.
GAZETTEER_ID = "gazetteer"
# Listed names that are also English words ("Time", "Reading"): not in title-case headings.
GAZETTEER_WORD_ID = "gazetteer-word"
NAME_ENTITIES = {"PERSON", "NORP", "ORG", "GPE", "LOC", "FAC", "PRODUCT"}
BRANDS = (
    "Adidas", "Airbnb", "Big Mac", "Burger King", "Coca-Cola", "Coke", "Disney",
    "Facebook", "Frappuccino", "Google", "IKEA", "Instagram", "KFC", "KitKat", "Lego",
    "McDonald", "McMuffin", "McNugget", "Microsoft", "Netflix", "Nike", "Nutella",
    "Oreo", "Pepsi", "PlayStation", "Samsung", "Snapchat", "Sony", "Spotify",
    "Starbucks", "Tesla", "TikTok", "Toyota", "Uber", "Walmart", "WhatsApp", "Whopper",
    "Xbox", "YouTube",
)
DEMONYMS = (
    "African", "Algerian", "American", "Arab", "Argentinian", "Asian", "Australian",
    "Austrian", "Belgian", "Brazilian", "British", "Canadian", "Chilean", "Chinese",
    "Colombian", "Cuban", "Danish", "Dutch", "Egyptian", "English", "European",
    "Finnish", "French", "German", "Greek", "Icelandic", "Indian", "Indonesian",
    "Iranian", "Irish", "Israeli", "Italian", "Japanese", "Kenyan", "Korean", "Latin",
    "Mediterranean", "Mexican", "Moroccan", "Nigerian", "Nordic", "Norwegian",
    "Pakistani", "Peruvian", "Portuguese", "Russian", "Saudi", "Scandinavian",
    "Scottish", "Spanish", "Swedish", "Swiss", "Thai", "Tunisian", "Turkish",
    "Vietnamese", "Welsh",
)
# A capitalised word that opens a sentence is a name when spaCy tags it PROPN, no
# lexicon lists it and it is rarer than this as a lowercase word.
NAME_MAX_ZIPF = 2.5
# Commercial spellings: an inner capital (McMuffin, iPhone) or a trademark sign.
BRAND_SHAPES = (
    [{"TEXT": {"REGEX": r"^(?:[a-z]+[A-Z]|[A-Z][a-z]+[A-Z])[A-Za-z]*$"}}],
    [{"IS_TITLE": True}, {"ORTH": {"IN": ["®", "™"]}}],
)

# Cohesive devices counted for connective density, longest phrases first.
CONNECTIVES = re.compile(
    r"(?<!\S)(?:on the other hand|as a result|even though|for example|for instance|"
    r"in addition|in contrast|so that|after|also|although|and|because|before|but|"
    r"consequently|furthermore|however|if|instead|meanwhile|moreover|nevertheless|"
    r"or|since|so|then|therefore|though|thus|unless|until|when|whereas|while|yet)"
    r"(?!\S)"
)
# These link clauses only when they are not prepositions.
PREPOSITIONAL = {"after", "before", "since", "until"}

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


class Sense(BaseModel):
    """A content word's WordNet sense, resolved from its sentence."""

    pos: str  # spaCy POS: NOUN, VERB, ADJ or ADV
    synset: str
    definition: str
    rank: int  # 1 = commonest sense of the lemma in this POS
    synsets: int  # senses of the lemma in this POS
    cross_pos: bool = False  # another POS of the lemma has more senses
    multiword: bool = False  # an idiom, compound or phrasal verb read as one unit
    compositional: bool = False  # a literal two-word compound: its meaning is its parts'
    lexname: str = ""  # WordNet domain of the resolved sense, e.g. "noun.possession"
    primary_lexname: str = ""  # domain of the lemma's commonest sense in this POS

    @property
    def polysemous(self) -> bool:
        return self.synsets >= POLYSEMY_MIN_SYNSETS

    @property
    def depth_target(self) -> bool:
        """A secondary sense of a polysemous word, or a homograph in a minor POS."""
        return self.cross_pos or (self.polysemous and self.secondary)

    @property
    def secondary(self) -> bool:
        return self.rank >= SECONDARY_RANK

    @property
    def shifted(self) -> bool:
        """A secondary sense in another semantic domain than the commonest sense.

        Splits within one domain ("rules", "channels") are minor polysemy and, like a
        spurious Lesk pick, are not treated as a different meaning.
        """
        return self.secondary and self.lexname != self.primary_lexname

    @property
    def label(self) -> str:
        return f"{self.pos}: {short_definition(self.definition, 8)}"


class PolysemyProfile(BaseModel):
    content_words: int  # content-word tokens that were resolved
    polysemous_words: int
    secondary_usages: int  # polysemous tokens used in a non-primary sense
    polysemy_score: float | None  # % of content-word tokens that are polysemous


class Mwe(BaseModel):
    """An idiom, compound or phrasal verb that reads as one lexical unit."""

    phrase: str  # lemma form: "give up"
    surface: str  # as written, first to last word: "turned the offer down"
    kind: str  # "idiom" or "phrasal verb"
    pos: str  # spaCy-style POS of the unit
    definition: str  # WordNet gloss

    @property
    def label(self) -> str:
        return f"{self.pos}: {short_definition(self.definition, 8)}"


class MweProfile(BaseModel):
    expressions: list[Mwe]
    mwe_count: int | None  # None without WordNet
    mwe_density: float | None  # per 100 words; None without WordNet or words


class LexicalMetrics(BaseModel):
    content_lemmas: int  # unique (lemma, POS) pairs
    cefr_distribution: dict[str, int]
    cefr_distribution_pct: dict[str, float]
    cefr_examples: dict[str, list[str]]  # unique lemmas per band, sorted
    mean_zipf: float
    jargon_candidates: list[TargetWord]  # rarest first
    # Share of words, names excluded, in each list; None if the list is not bundled.
    ngsl_coverage_pct: float | None
    nawl_coverage_pct: float | None


class SyntacticMetrics(BaseModel):
    sentence_count: int
    mean_sentence_length: float
    clauses_per_sentence: float
    mean_tree_depth: float
    passives_per_sentence: float
    complex_nominal_ratio: float  # share of head nouns that carry a modifier
    connective_density: float  # connectives per word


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
    proper_nouns: list[str]  # names and brands as written, in order of first use


def cue_follows(window: list[Token]) -> bool:
    """Whether the words right after an item explain it.

    Only the text immediately after the item counts: "(", a dash, "meaning", "such as",
    "i.e.", "e.g.", or an appositive ", <1-6 word phrase>,". An earlier clause never does.
    """
    last = window[-1]
    rest = last.doc.text[last.idx + len(last.text) : last.sent.end_char]
    if CUE_AFTER.match(rest):
        return True
    appositive = APPOSITIVE_AFTER.match(rest)
    return bool(appositive) and appositive[1].split()[0].lower() not in NOT_GLOSS_OPENERS


def rated_lemma(token: Token) -> str:
    """The lowercase word a token is rated and listed by: its lemma, or as written."""
    form = token.lower_
    return form if form in FORM_RATED else token.lemma_.lower()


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


def _is_cue(token: Token) -> bool:
    """Whether a word can steer Lesk: a noun, verb or name, or a rare (domain) adjective.

    Everyday modifiers such as "long" share words with many definitions and hijack it.
    """
    if token.is_stop or not token.is_alpha:
        return False
    if token.pos_ == "ADJ":
        return zipf_frequency(token.lemma_.lower(), "en") < EVERYDAY_ZIPF
    return token.pos_ in {"NOUN", "VERB", "PROPN"}


def _cues(sentence: Iterable[Token], skip: set[int]) -> set[str]:
    """Lowercase forms and lemmas of the sentence's cue words, minus token indices in `skip`."""
    return {
        form
        for other in sentence
        if other.i not in skip and _is_cue(other)
        for form in (other.lower_, other.lemma_.lower())
    }


def _local_context(token: Token, skip: set[int]) -> set[str]:
    """Cue words of the token's own clause: its head, arguments and modifiers (with a
    preposition's object), the verb it hangs from and that verb's comma-free coordinated
    or purpose verbs, and a window of WINDOW words bounded by commas and clause
    punctuation, so a neighbouring clause cannot steer the sense."""
    doc = token.doc
    governor = token.head
    while governor.dep_ in {"prep", "pobj"} and governor.head is not governor:
        governor = governor.head
    near = [token.head, governor, *token.children, *token.head.children]
    for verb in (governor, token.head):
        for other in verb.children:
            if other.dep_ in CLAUSE_MATES:
                near += [other, *other.children, *(g for c in other.children for g in c.children)]
    near += [grand for child in near if child.dep_ == "prep" for grand in child.children]
    near = [
        other
        for other in near
        if (other.dep_ in LOCAL_DEPS or other.pos_ in {"VERB", "AUX"})
        and not any(w.text in CLAUSE_BREAKS for w in doc[min(token.i, other.i) : max(token.i, other.i) + 1])
    ]
    for step in (-1, 1):
        index = token.i + step
        while 0 <= index < len(doc) and abs(index - token.i) <= WINDOW:
            if doc[index].text in CLAUSE_BREAKS:
                break
            near.append(doc[index])
            index += step
    return _cues([w for w in near if w.lemma_ != token.lemma_], skip | {token.i})


def _count(synset, lemma: str) -> int:
    """SemCor tag count of the word within one sense (0 where the corpus is absent)."""
    try:
        return sum(
            entry.count() for entry in synset.lemmas() if entry.name().lower() == lemma
        )
    except Exception:  # offline fakes carry no frequencies
        return 0


def _surface_end(token: Token) -> int:
    """Doc index after a name, taking in a possessive clitic: McDonald's, not McDonald."""
    following = token.doc[token.i + 1 : token.i + 2]
    if following and following[0].dep_ == "case" and following[0].text in POSSESSIVES:
        return token.i + 2
    return token.i + 1


def _opens_clause(token: Token) -> bool:
    """Whether the word's position alone would explain a capital letter."""
    if token.is_sent_start or not token.i:
        return True
    previous = token.nbor(-1)
    return previous.is_space or previous.text[-1] in CAPITALISERS


def _is_heading(doc: Doc) -> bool:
    """Whether a paragraph is a title-case heading, whose capitals mark no names."""
    return all(t.is_title for t in doc if t.is_alpha and not t.is_stop)


@lru_cache(maxsize=None)
def _corpus(name: str):
    """A loaded NLTK corpus reader, or None if NLTK or its data cannot be used."""
    try:
        use_bundled_nltk_data()
        from nltk import corpus

        reader = getattr(corpus, name)
        reader.ensure_loaded()
    except Exception:  # absent or damaged data must never stop STAT
        return None
    return reader


def download_corpora() -> None:
    """Fetch corpora missing from the bundle into the environment; offline is not fatal."""
    import nltk

    folder = str(Path(sys.prefix, "nltk_data"))
    for name in CORPORA:
        if _corpus(name) is None and not nltk.download(
            name, download_dir=folder, quiet=True
        ):
            print(f"NLTK corpus '{name}' was not downloaded; STAT runs without it.")


def _word_families(path: Path) -> frozenset[str] | None:
    """Every form in a word-family file, in American spelling; None without one."""
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # the official NAWL file is Windows-1252
        text = path.read_text(encoding="cp1252")
    return frozenset(
        american_spelling(form)
        for line in text.lower().splitlines()
        if not line.startswith("#")
        for form in WORDLIST_SEPARATOR.split(line)
        if form
    )


def connective_matches(sentences: list[list[Token]]) -> list[str]:
    """Every connective of the sentences (lists of word tokens), lowercase, in order."""
    found = []
    for words in sentences:
        # "_" hides prepositions and the intensifier "so" from the pattern.
        text = " ".join(
            "_"
            if (token.lower_ in PREPOSITIONAL and token.dep_ == "prep")
            or (token.lower_ == "so" and token.head.pos_ in {"ADJ", "ADV"}
                and token.dep_ == "advmod")
            else token.lower_
            for token in words
        )
        found += CONNECTIVES.findall(text)
    return found


def _connective_density(sentences: list[list[Token]]) -> float:
    total = sum(map(len, sentences))
    return round(len(connective_matches(sentences)) / total, 4) if total else 0.0


def word_sentences(docs: Iterable[Doc]) -> list[list[Token]]:
    """Each sentence of the documents as its word tokens; sentences without words go."""
    return [
        words
        for doc in docs
        for sent in doc.sents
        if (words := [token for token in sent if _is_word(token)])
    ]


def doc_tokens(doc: Doc) -> list[Token]:
    """A parsed text's tokens without spaces and hyphens, as keyword matching sees them."""
    return [token for token in doc if not (token.is_space or token.text == "-")]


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
        connective_density=_connective_density(sentences),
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
    if zipf >= EVERYDAY_ZIPF:
        return CEFRLevel.B1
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


def level_band(level: str) -> int:
    """Whole CEFR band of a granular level (A1 = 0 ... C2 = 5): "B1+" is in B1's band."""
    return _level_step(level) // 2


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


def advanced_pct(diagnosis: TextDiagnosis) -> float:
    """Share of distinct content words at B2, C1 or C2."""
    return sum(diagnosis.lexical.cefr_distribution_pct[b] for b in ADVANCED_BANDS)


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
    def __init__(self, wordlist_dir: Path = WORDLIST_DIR) -> None:
        self._nlp = spacy.load("en_core_web_sm")
        self._cefr = CEFRAnalyzer()
        self._ngsl = _word_families(wordlist_dir / "ngsl.csv")
        if self._ngsl is not None:  # numbers, days and months are published apart
            self._ngsl |= _word_families(wordlist_dir / "ngsl_sup.csv") or frozenset()
        self._nawl = _word_families(wordlist_dir / "nawl.csv")
        _corpus("wordnet")  # loaded before requests arrive on several threads
        self._mwe_index: tuple[object, PhraseMatcher] | None = None  # built on first use
        self._mwe_lock = threading.Lock()
        # Matched on lemmas, so each fixed expression is keyed by its own lemmas.
        self._fixed = {
            " ".join(token.lemma_.lower() for token in doc): entry
            for doc, entry in zip(
                self._nlp.pipe(FIXED_EXPRESSIONS), FIXED_EXPRESSIONS.values()
            )
        }
        self._add_gazetteer()

    def _add_gazetteer(self) -> None:
        """Brand, demonym, place, first-name and acronym patterns, ahead of `ner`."""
        patterns = [
            (label, [{"ORTH": token.text} for token in self._nlp.make_doc(name)], GAZETTEER_ID)
            for label, group in (("PRODUCT", BRANDS), ("NORP", DEMONYMS))
            for name in group
        ]
        patterns += [("PRODUCT", shape, GAZETTEER_ID) for shape in BRAND_SHAPES]
        patterns += self._listed_name_patterns()
        if corpus := _corpus("names"):
            # Many names are also words ("Will", "Rose"), so only unlisted ones count.
            unlisted = sorted(
                {name for name in corpus.words() if not self._in_lexicon(name.lower())}
            )
            patterns.append(("PERSON", [{"ORTH": {"IN": unlisted}}], GAZETTEER_ID))
        self._nlp.add_pipe("entity_ruler", before="ner").add_patterns(
            [
                {"label": label, "pattern": pattern, "id": pattern_id}
                for label, pattern, pattern_id in patterns
            ]
        )

    def _listed_name_patterns(self) -> list[tuple[str, str | list[dict], str]]:
        """Places, curated given names and acronyms, matched in this capitalisation only.

        A one-word entry that is also an English word ("Reading", "Nice", "Mark",
        "WHO") counts inside a sentence, or at its start where spaCy tags it PROPN,
        and never in a title-case heading. Places that are stop words ("Of", a
        Turkish town) are left out.
        """
        stop_words = self._nlp.Defaults.stop_words
        patterns: list[tuple[str, str | list[dict], str]] = []
        groups = [*place_names().items(), *extended_names().items()]
        for label, names in groups:
            curated = label in {"PERSON", "ORG"}
            common: set[str] = set()
            for name in sorted(names):
                if len(name) < 2:
                    continue
                if " " in name or "-" in name or not self._is_common_word(name.lower()):
                    patterns.append((label, name, GAZETTEER_ID))
                elif curated or name.lower() not in stop_words:
                    common.add(name)
            if common:
                listed = {"ORTH": {"IN": sorted(common)}}
                patterns += [
                    (label, [{**listed, "IS_SENT_START": False}], GAZETTEER_WORD_ID),
                    (label, [{**listed, "POS": "PROPN"}], GAZETTEER_WORD_ID),
                ]
        return patterns

    def _is_common_word(self, word: str) -> bool:
        """Whether a lowercase word is a stop word or a lowercase WordNet lemma.

        cefrpy is no test here: it lists many place names ("paris", "rabat").
        """
        if word in self._nlp.Defaults.stop_words:
            return True
        if (wordnet := _corpus("wordnet")) is None:
            return False
        try:
            with WORDNET_LOCK:
                return any(lemma.name() == word for lemma in wordnet.lemmas(word))
        except Exception:  # offline fakes and a damaged corpus list no lemmas
            return bool(wordnet.synsets(word))

    def _in_lexicon(self, word: str) -> bool:
        """Whether cefrpy or WordNet knows the lowercase word."""
        if any(
            self._cefr.is_word_in_database(form)
            for form in (word, american_spelling(word))
        ):
            return True
        if (wordnet := _corpus("wordnet")) is None:
            return False
        with WORDNET_LOCK:
            return bool(wordnet.synsets(word))

    def is_name(self, token: Token) -> bool:
        """Whether a capitalised token is a brand, demonym, place or other name.

        Listed names count anywhere. A word no lexicon lists counts inside a sentence,
        and at its start where spaCy tags it PROPN and it is rare in lowercase.
        """
        if token.is_lower or not any(char.isalpha() for char in token.text):
            return False
        if token.ent_id_ == GAZETTEER_ID:
            return True
        if token.ent_id_ == GAZETTEER_WORD_ID:
            return not _is_heading(token.doc)
        if self._in_lexicon(token.lower_) or self._in_lexicon(token.lemma_.lower()):
            return False
        return not _opens_clause(token) or (
            token.pos_ == "PROPN" and zipf_frequency(token.lower_, "en") < NAME_MAX_ZIPF
        )

    def _name_forms(self, tokens: Iterable[Token]) -> set[str]:
        return {token.lower_ for token in tokens if self.is_name(token)}

    def _proper_nouns(self, tokens: list[Token]) -> list[str]:
        """Names and brands, adjacent or hyphenated tokens joined, for the model.

        A dictionary word tagged PROPN counts only inside a named entity of a
        paragraph that is not a title-case heading: the model mislabels those.
        """
        headings = {doc for doc in {token.doc for token in tokens} if _is_heading(doc)}
        spans: list[list[Token]] = []
        for token in tokens:
            entity = (
                token.pos_ == "PROPN"
                and not token.is_lower
                and token.ent_type_ in NAME_ENTITIES
                and token.doc not in headings
            )
            if not (entity or self.is_name(token)):
                continue
            last = spans[-1][-1] if spans else None
            if (
                last
                and last.doc is token.doc
                and (
                    token.i == last.i + 1
                    or (token.i == last.i + 2 and token.nbor(-1).text == "-")
                )
            ):
                spans[-1].append(token)
            else:
                spans.append([token])
        return list(
            dict.fromkeys(
                span[0].doc[span[0].i : _surface_end(span[-1])].text for span in spans
            )
        )

    def lookup(self, lemma: str, pos: str) -> tuple[CEFRLevel, float, bool]:
        """Return (level, Zipf frequency, is_inferred) for a lowercase lemma.

        British spellings are rated by their American form, falling back to the
        spelling as written. Zipf frequency is always that of the written lemma.
        Everyday words that cefrpy lacks or rates C2 are rated by frequency instead.
        """
        zipf = zipf_frequency(lemma, "en")
        for form in dict.fromkeys((american_spelling(lemma), lemma)):
            level = self._cefr.get_word_pos_level_CEFR(
                form, CONTENT_POS[pos], avg_level_not_found_pos=True
            )
            if level is not None:
                break
        if level is not None and level is not CEFRLevel.C2:
            return level, zipf, False
        if everyday := EVERYDAY_WORDS.get(lemma):
            return everyday, zipf, True
        if level is None or zipf >= EVERYDAY_ZIPF:
            return infer_level_from_zipf(zipf), zipf, True
        return level, zipf, False

    def synonym_hints(
        self, text: str, lemmas: Iterable[str], target: str, limit: int = 2
    ) -> dict[str, list[str]]:
        """Up to `limit` same-sense WordNet synonyms within the target's band.

        Offered only if cefrpy lists the word at or below the band, it is at least as
        frequent as the word it replaces, and the shared sense is one of that word's
        commonest too. The frequency test catches part-of-speech ratings that cefrpy
        sets too low, which suggested "subsequent" and "advanced" for "later". Never
        a broader (hypernym) word, which would bleach a specific noun into "person"
        or "thing". Empty without WordNet.
        """
        if (wordnet := _corpus("wordnet")) is None:
            return {}
        ceiling = CEFRLevel.from_str(target.removesuffix("+"))
        wanted = set(lemmas)
        hints: dict[str, list[str]] = {}
        for token in self.tokens(text):
            lemma = token.lemma_.lower()
            if lemma not in wanted or lemma in hints or token.pos_ not in CONTENT_POS:
                continue
            found: list[str] = []
            floor = max(HINT_MIN_ZIPF, self.lookup(lemma, token.pos_)[1])
            for word in self._related_words(wordnet, lemma, token.pos_):
                level, zipf, is_inferred = self.lookup(word, token.pos_)
                if not is_inferred and level <= ceiling and zipf >= floor:
                    found.append(word)
                    if len(found) == limit:
                        break
            if found:
                hints[lemma] = found
        return hints

    def _related_words(self, wordnet, lemma: str, pos: str) -> list[str]:
        """Synonyms (adjectives: and similar words), commonest sense first."""
        letter = WORDNET_POS[pos]
        with WORDNET_LOCK:
            return list(
                dict.fromkeys(
                    word
                    for sense in wordnet.synsets(lemma, pos=letter)[:HINT_SENSES]
                    for synset in (sense, *(sense.similar_tos() if pos == "ADJ" else ()))
                    for word in synset.lemma_names()
                    # Multiword entries ("give_up") and names cannot be rated.
                    if word != lemma
                    and word.isalpha()
                    and word.islower()
                    and synset in wordnet.synsets(word, pos=letter)[:HINT_SENSES]
                )
            )

    @lru_cache(maxsize=8192)  # noqa: B019 - one profiler lives for the whole process
    def _signature(self, synset) -> frozenset[str]:
        """Lemmatised content words of a sense's definition, usage examples and
        immediate hypernym definition. Call under WORDNET_LOCK."""
        texts = [synset.definition()]
        texts += getattr(synset, "examples", list)()
        texts += [parent.definition() for parent in synset.hypernyms()[:1]]
        return frozenset(
            token.lemma_.lower()
            for token in self._nlp(" ".join(texts))
            if _is_content(token)
        )

    def _best_sense(self, context: set[str], lemma: str, senses: list):
        """Sense with the most overlap between context and signature, plus a log-scaled
        SemCor prior so a rare sense cannot win on weak overlap. Ties go to the
        commonest (first) sense. Call under WORDNET_LOCK."""
        if len(senses) == 1:
            return senses[0]
        name = lemma.replace(" ", "_")
        scores = [
            len(context & self._signature(sense))
            + PRIOR_WEIGHT * math.log1p(_count(sense, name))
            for sense in senses
        ]
        return senses[scores.index(max(scores))]

    def sense_of(self, token: Token) -> Sense | None:
        """WordNet sense of a content token: spaCy POS plus a clause-scoped Lesk.

        None without WordNet or for an unlisted word. The context is the token's own
        clause neighbourhood; WordNet's commonest sense wins when nothing overlaps.
        """
        letter = WORDNET_POS.get(token.pos_)
        if letter is None or (wordnet := _corpus("wordnet")) is None:
            return None
        lemma = token.lemma_.lower()
        context = _local_context(token, set())
        try:
            with WORDNET_LOCK:
                senses = wordnet.synsets(lemma, pos=letter)
                if not senses:
                    return None
                chosen = self._best_sense(context, lemma, senses)
                # A homograph used in a POS where another POS has more senses.
                cross_pos = any(
                    len(wordnet.synsets(lemma, pos=other)) > len(senses)
                    for other in WORDNET_POS.values()
                )
                return Sense(
                    pos=token.pos_,
                    synset=chosen.name(),
                    definition=neutral_definition(chosen),
                    rank=senses.index(chosen) + 1,
                    synsets=len(senses),
                    cross_pos=cross_pos,
                    lexname=chosen.lexname(),
                    primary_lexname=senses[0].lexname(),
                )
        except Exception:  # a damaged corpus must never stop STAT
            return None

    def keyword_senses(self, keyword: str, tokens: list[Token]) -> list[Sense]:
        """Sense of each occurrence of a keyword.

        A multi-word lexeme is resolved as one unit; any other keyword on its last
        content word.
        """
        senses = []
        for window in self.occurrences(keyword, tokens):
            if len(window) > 1 and (sense := self._phrase_sense(window)):
                senses.append(sense)
                continue
            for token in reversed(window):
                if token.pos_ in CONTENT_POS and (sense := self.sense_of(token)):
                    senses.append(sense)
                    break
        return senses

    def _phrase_sense(self, window: list[Token]) -> Sense | None:
        """Sense of a multi-word lexeme that WordNet (or FIXED_EXPRESSIONS) lists, else None."""
        if (wordnet := _corpus("wordnet")) is None:
            return None
        phrase = " ".join(token.lemma_.lower() for token in window)
        if extra := self._fixed.get(phrase):
            letter, definition = extra
            return Sense(
                pos=WORDNET_POS_NAMES[letter],
                synset=f"{phrase}.extra",
                definition=definition,
                rank=1,
                synsets=1,
                multiword=True,
            )
        try:
            with WORDNET_LOCK:
                senses = wordnet.synsets(phrase.replace(" ", "_"))
                if not senses:
                    return None
                skip = {token.i for token in window}
                context = _local_context(window[-1], skip)
                chosen = self._best_sense(context, phrase, senses)
                return Sense(
                    pos=WORDNET_POS_NAMES[chosen.pos()],
                    synset=chosen.name(),
                    definition=neutral_definition(chosen),
                    rank=senses.index(chosen) + 1,
                    synsets=len(senses),
                    multiword=True,
                    compositional=self._compositional(window, chosen),
                )
        except Exception:  # a damaged corpus must never stop STAT
            return None

    def _compositional(self, window: list[Token], synset) -> bool:
        """Whether a contiguous two-word compound is literal: "stone wall", not "heavy metal".

        Both words must be everyday (A1-B1) and each must be named by the sense: its lemma
        recurs in the gloss or hypernyms, or one of its own senses is a kind of the same
        hypernym ("stone wall" and "wall" are both kinds of fence). Call under WORDNET_LOCK.
        """
        wordnet = _corpus("wordnet")
        if wordnet is None or len(window) != 2 or window[-1].dep_ == "prt":
            return False
        parents = set(synset.hypernyms())
        named = {token.lemma_.lower() for token in self.parse(synset.definition())}
        named |= {
            part
            for parent in parents
            for name in parent.lemma_names()
            for part in name.lower().split("_")
        }
        return all(
            token.pos_ in CONTENT_POS
            and self.lookup(lemma := token.lemma_.lower(), token.pos_)[0] <= COMPOSITIONAL_MAX_LEVEL
            and (
                lemma in named
                or any(
                    parents & set(sense.hypernyms())
                    for sense in wordnet.synsets(lemma, pos=WORDNET_POS[token.pos_])
                )
            )
            for token in window
        )

    def _mwe_matcher(self, wordnet) -> PhraseMatcher:
        """Matcher over WordNet's multi-word lemmas, built once per corpus."""
        with self._mwe_lock:
            if self._mwe_index is None or self._mwe_index[0] is not wordnet:
                with WORDNET_LOCK:
                    names = {
                        name.replace("_", " ")
                        for name in wordnet.all_lemma_names()  # capitals mark names
                        if name.islower()
                        and len(parts := name.split("_")) in MWE_LENGTHS
                        and all(part.isalpha() for part in parts)
                    }
                matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
                matcher.add("MWE", list(self._nlp.tokenizer.pipe(sorted(names | self._fixed.keys()))))
                self._mwe_index = wordnet, matcher
            return self._mwe_index[1]

    def _mwe_entry(self, wordnet, phrase: str, pos: str | None = None) -> tuple[str, str] | None:
        """(WordNet POS, definition) of a phrase's commonest sense, if it is listed."""
        if phrase in self._fixed:
            return self._fixed[phrase]
        with WORDNET_LOCK:
            senses = wordnet.synsets(phrase.replace(" ", "_"), pos=pos)
            return (senses[0].pos(), neutral_definition(senses[0])) if senses else None

    def mwe_profile(self, text: str) -> MweProfile:
        """Idioms, compounds and phrasal verbs of a text, with their density per 100 words.

        Phrasal verbs come from `prt` arcs, so a separable one ("turn the offer down")
        counts; contiguous WordNet lemmas are matched on lowercase lemmas. Each token
        belongs to one expression. Everything is None without WordNet.
        """
        unavailable = MweProfile(expressions=[], mwe_count=None, mwe_density=None)
        if (wordnet := _corpus("wordnet")) is None:
            return unavailable
        doc = self.parse(unwrap_lines(text))
        try:
            found = self._mwes(doc, wordnet)
        except Exception:  # a damaged corpus must never stop STAT
            return unavailable
        return MweProfile(
            expressions=found,
            mwe_count=len(found),
            mwe_density=_percentage(len(found), sum(map(_is_word, doc))),
        )

    def _mwes(self, doc: Doc, wordnet) -> list[Mwe]:
        """Phrasal verbs first, then contiguous lemmas, in order of position."""
        found: list[tuple[int, Mwe]] = []
        used: set[int] = set()
        for particle in doc:
            head = particle.head
            if particle.dep_ != "prt" or head.pos_ != "VERB" or head.i > particle.i:
                continue
            phrase = f"{head.lemma_} {particle.lemma_}".lower()
            if entry := self._mwe_entry(wordnet, phrase, "v"):
                used |= {head.i, particle.i}
                span = doc[head.i : particle.i + 1]
                found.append((head.i, Mwe(
                    phrase=phrase, surface=span.text, kind="phrasal verb",
                    pos="VERB", definition=entry[1],
                )))  # fmt: skip
        lemmas = Doc(doc.vocab, words=[token.lemma_.lower() for token in doc])
        for span in filter_spans(
            lemmas[start:end] for _, start, end in self._mwe_matcher(wordnet)(lemmas)
        ):
            tokens = doc[span.start : span.end]
            if used.intersection(range(span.start, span.end)) or all(
                token.is_stop or token.pos_ == "PROPN" for token in tokens
            ):
                continue
            entry = self._mwe_entry(wordnet, span.text)
            if entry and span.text not in self._fixed:
                with WORDNET_LOCK:
                    commonest = wordnet.synsets(span.text.replace(" ", "_"))[0]
                    if self._compositional(list(tokens), commonest):
                        continue
            # "go to" is a verb and its preposition, not a lexeme (a particle is above).
            if entry and not (
                len(tokens) == 2 and entry[0] == "v" and tokens[-1].pos_ == "ADP"
            ):
                found.append((span.start, Mwe(
                    phrase=span.text, surface=tokens.text, kind="idiom",
                    pos=WORDNET_POS_NAMES[entry[0]], definition=entry[1],
                )))  # fmt: skip
        return [mwe for _, mwe in sorted(found, key=lambda pair: pair[0])]

    def contextual_senses(
        self, tokens: list[Token], skip: set[int] = frozenset()
    ) -> list[tuple[Token, Sense]]:
        """Resolved senses of ordinary content words, skipping token indices in `skip`."""
        found = []
        for token in tokens:
            if (
                token.i in skip
                or not _is_content(token)
                or (not token.is_lower and self.is_name(token))
            ):
                continue
            if sense := self.sense_of(token):
                found.append((token, sense))
        return found

    def polysemy_profile(self, text: str) -> PolysemyProfile:
        """Vocabulary-depth profile; the score is None if no word could be resolved."""
        senses = [s for _, s in self.contextual_senses(self.tokens(unwrap_lines(text)))]
        many = [s for s in senses if s.polysemous]
        return PolysemyProfile(
            content_words=len(senses),
            polysemous_words=len(many),
            secondary_usages=sum(s.secondary for s in many),
            polysemy_score=_percentage(len(many), len(senses)) if senses else None,
        )

    def parse(self, text: str) -> Doc:
        """Tagged and lemmatised document, from the shared spaCy pipeline."""
        return self._nlp(text)

    def tokens(self, text: str) -> list[Token]:
        """Parsed tokens without spaces and hyphens, as keyword matching sees them."""
        return doc_tokens(self.parse(text))

    def paragraphs(self, text: str) -> list[Doc]:
        """Each paragraph parsed on its own, so unpunctuated headings stay sentences."""
        return list(self._nlp.pipe(PARAGRAPH_BREAK.split(unwrap_lines(text))))

    def without_keywords(self, text: str, keywords: Iterable[str]) -> str:
        """`text` with every occurrence of the keywords cut out (the lexical floor)."""
        tokens = self.tokens(text)
        spans = sorted(
            (window[0].idx, window[-1].idx + len(window[-1]))
            for keyword in keywords
            for window in self.occurrences(keyword, tokens)
        )
        kept, start = [], 0
        for begin, end in spans:
            kept.append(text[start:begin])
            start = max(start, end)
        return "".join([*kept, text[start:]])

    def rated_words(self, tokens: list[Token]) -> list[Token]:
        """The content words that are rated: no names, numbers or function words."""
        return [token for token in self._ordinary(tokens) if _is_content(token)]

    def _ordinary(self, tokens: list[Token]) -> list[Token]:
        """Words that are not names: the vocabulary that is rated and covered."""
        names = self._name_forms(tokens)
        return [
            token
            for token in tokens
            if token.pos_ != "PROPN" and (token.is_lower or token.lower_ not in names)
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
        found = [
            window
            for window in windows
            if all(forms(token) & want for token, want in zip(window, wanted))
        ]
        if found or size != 2:
            return found
        # A separable phrasal verb: "turn the offer down" for "turn down".
        return [
            [token.head, token]
            for token in tokens
            if token.dep_ == "prt"
            and token.head.i < token.i
            and forms(token.head) & wanted[0]
            and forms(token) & wanted[1]
        ]

    def _is_concrete_noun(self, lemma: str, pos: str) -> bool:
        """A noun whose commonest WordNet sense is a person, food or physical object."""
        if pos != "NOUN" or (wordnet := _corpus("wordnet")) is None:
            return False
        with WORDNET_LOCK:
            senses = wordnet.synsets(lemma, pos="n")[:1]
            return bool(senses) and senses[0].lexname() in CONCRETE_LEXNAMES

    def words_above(
        self,
        text: str,
        target: str,
        keywords: Iterable[str] = (),
        names_from: str = "",
    ) -> dict[str, str]:
        """Content lemmas rated above the target's band, as lemma -> level.

        Listed in order of first use. Exempt are the `keywords`, proper nouns, brands
        and demonyms, and capitalised words that also occur capitalised inside a
        sentence, in `text` or in `names_from`: spaCy tags some of them as ADJ.
        Concrete nouns up to one band above the target are also exempt (C1+ never).
        """
        step = _level_step(target)  # rejects an unknown level
        ceiling = CEFRLevel.from_str(GRANULAR_LEVELS[step].removesuffix("+"))
        paragraphs = [
            self.tokens(paragraph)
            for paragraph in PARAGRAPH_BREAK.split(unwrap_lines(text))
        ]
        evidence = [
            token
            for tokens in (*paragraphs, self.tokens(unwrap_lines(names_from)))
            for token in tokens
        ]
        names = self._name_forms(evidence) | {
            token.lower_
            for token in evidence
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
                    or (not token.is_lower and token.lower_ in names)
                ):
                    continue
                lemma = rated_lemma(token)
                level = self.lookup(lemma, token.pos_)[0]
                limit = above.get(lemma, ceiling)
                # A concrete noun may sit one band higher: "scientist" must not
                # become "people". C1-C2 and abstract or non-noun words stay flagged.
                if (
                    level > limit
                    and level.value <= limit.value + 1
                    and level < CEFRLevel.C1
                    and self._is_concrete_noun(lemma, token.pos_)
                ):
                    continue
                if level > limit:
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
        doc = self._nlp(unwrap_lines(text), disable=["parser"])
        names = self._name_forms(doc)
        for token in doc:
            if not _is_word(token):
                continue
            total += 1
            if not _is_content(token) or (
                not token.is_lower and token.lower_ in names
            ):
                continue
            content += 1

            lemma = rated_lemma(token)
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
        sentences = word_sentences(self.paragraphs(text))
        tokens = [token for words in sentences for token in words]
        ordinary = self._ordinary(tokens)
        content = [token for token in ordinary if _is_content(token)]
        lexical = self._lexical_metrics(content, ordinary)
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
            proper_nouns=self._proper_nouns(tokens),
        )

    def _lexical_metrics(
        self, content: list[Token], ordinary: list[Token]
    ) -> LexicalMetrics:
        # One lookup per (lemma, POS), however often the pair occurs.
        seen: dict[tuple[str, str], tuple[CEFRLevel, float, bool]] = {}
        jargon: dict[str, TargetWord] = {}
        for token in content:
            lemma = rated_lemma(token)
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
            **self._list_coverage(ordinary),
        )

    def _list_coverage(self, tokens: list[Token]) -> dict[str, float | None]:
        """Percentage of alphabetic words found, as written or as lemma, per list."""
        forms = [
            {american_spelling(t.lower_), american_spelling(t.lemma_.lower())}
            for t in tokens
            if t.is_alpha
        ]
        return {
            f"{name}_coverage_pct": None
            if families is None
            else _percentage(sum(not families.isdisjoint(f) for f in forms), len(forms))
            for name, families in (("ngsl", self._ngsl), ("nawl", self._nawl))
        }


@lru_cache(maxsize=1)
def get_profiler() -> LexicalProfiler:
    """Shared instance, so models load once per process."""
    return LexicalProfiler()
