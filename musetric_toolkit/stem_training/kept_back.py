from __future__ import annotations

import re
from functools import cache

from musetric_toolkit.stem_sources.fetch.authors import load
from musetric_toolkit.stem_training.manifest import AUTHORS_FILE, CATALOG, checked_pin

GUARD, RECORDS = (CATALOG / "second_guard.json", "https://zenodo.org/records/")
LET_GO = CATALOG / "second_guard.settings.json"
NOBODY = "(?!)"
PLACES = {
    "8147434": (
        "ghent|\\bgh-|(?<![a-z0-9])p0\\d\\d_t\\d|(?:first|second)_violin_f\\d",
        NOBODY,
        NOBODY,
    ),
    "3601097": (
        (
            "string quartet of the hochschule "
            "d|duesseldorf-quartet|\\bdq-|(?<![a-z0-9])(?:quartet|violin|cello)_(?:long|phrase)_"
        ),
        "viola|cello|(?<![a-z])vl[ac](?![a-z])",
        "violin|vl\\d|_ref",
    ),
    "18696785": ("cnsm|\\bcn-\\d|player \\d+[/\\\\]scale_", "soloist", NOBODY),
}


@cache
def pins() -> set[str]:
    rows = load(GUARD)
    if not isinstance(rows, list):
        raise ValueError("Expected an array of reserved files in second_guard.json")
    for row in rows:
        checked_pin(row)
    return {row["sha256"] for row in rows}


@cache
def names_of(record: str) -> set[str]:
    return {
        name.lower()
        for entry in load(AUTHORS_FILE)
        if RECORDS + record in entry.get("pages", ())
        for name in (entry["author"], *entry.get("also", ()))
    }


@cache
def let_go(record: str) -> tuple[str, ...]:
    told = load(LET_GO)["named, and yet free to learn"] if LET_GO.exists() else {}
    return tuple(name.lower() for name in told.get(record, ()))


def words_in(told) -> list[str]:
    if isinstance(told, dict):
        return [word for pair in told.items() for one in pair for word in words_in(one)]
    if isinstance(told, (list, tuple, set)):
        return [word for one in told for word in words_in(one)]
    return [str(told)]


def of_the_guard(word: str) -> bool:
    def says(pattern):
        return re.search(pattern, word, re.I)

    def free_by_name(record):
        return any(name in word.lower() for name in let_go(record))

    return word in pins() or any(
        (
            (record in word or word.lower() in names_of(record) or says(place))
            and bool(says(shut) or not (says(free) or free_by_name(record)))
            for record, (place, free, shut) in PLACES.items()
        )
    )


def kept_back(rows) -> list[str]:
    return sorted(set(filter(of_the_guard, words_in(rows))))
