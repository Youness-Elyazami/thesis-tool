"""Offline lists of place names, given names and acronyms for STAT's entity ruler."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import geonamescache
import pycountry

EXTENDED_NAMES = Path(__file__).resolve().parent / "data" / "extended_proper_nouns.json"
# Alternate city names are kept only for large cities, and only in plain title case:
# geonames also lists airport codes and transliterations ("A-k'o-su-chen").
ALTERNATE_MIN_POPULATION = 1_000_000
TITLE_CASE_NAME = re.compile(r"[A-Z][a-z]+(?:[ -](?:[A-Z][a-z]+|al|el|de|la|of))*")


def _ascii(name: str) -> str:
    """The name without accents: "Fès" -> "Fes", "Sant Julià" -> "Sant Julia"."""
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _forms(names) -> set[str]:
    """Each name as written and without accents, with blank entries dropped."""
    return {form for name in names if name for form in (name.strip(), _ascii(name).strip())}


@lru_cache(maxsize=1)
def place_names() -> dict[str, frozenset[str]]:
    """Countries, subdivisions and cities as GPE; continents as LOC."""
    cache = geonamescache.GeonamesCache()
    countries = [
        getattr(country, field, None)
        for country in pycountry.countries
        for field in ("name", "common_name", "official_name")
    ]
    countries += [country["name"] for country in cache.get_countries().values()]
    cities = []
    for city in cache.get_cities().values():
        cities.append(city["name"])
        if city["population"] >= ALTERNATE_MIN_POPULATION:
            cities += filter(TITLE_CASE_NAME.fullmatch, city["alternatenames"])
    # "Korea, Republic of" is a catalogue form nobody writes in running text.
    gpe = {
        name
        for name in _forms([*countries, *cities])
        | _forms(sub.name for sub in pycountry.subdivisions)
        if "," not in name and "(" not in name
    }
    continents = _forms(c["name"] for c in cache.get_continents().values())
    return {"GPE": frozenset(gpe), "LOC": frozenset(continents - gpe)}


@lru_cache(maxsize=1)
def extended_names() -> dict[str, frozenset[str]]:
    """Curated given names (PERSON) and academic or international acronyms (ORG)."""
    data = json.loads(EXTENDED_NAMES.read_text(encoding="utf-8"))
    return {"PERSON": frozenset(data["names"]), "ORG": frozenset(data["acronyms"])}
