from __future__ import annotations

import json
import re
from functools import cache

from musetric_toolkit.stem_training.kept_back import words_in
from musetric_toolkit.stem_training.manifest import CATALOG

OUTLOOK = CATALOG / "outlook.json"
SET = re.compile(
    (
        "17813678|extreme metal "
        "vocals|(?<![a-z])emvd(?![a-z])|(?<![a-z0-9])singer\\d+_[a-z]+_"
    ),
    re.I,
)
NUMBER = re.compile("(?<![a-z0-9])singer[ _-]?(\\d+)", re.I)


@cache
def marked() -> tuple[set[str], set[tuple[str, str]], set[int]]:
    kept = [
        one
        for one in json.loads(OUTLOOK.read_text(encoding="utf-8"))["recordings"]
        if "only" in one
    ]
    named = {
        one[name].lower()
        for one in kept
        for name in ("song", "title", "singer", "player")
        if name in one
    }
    clips = {(str(one["round"]), one["single"]) for one in kept if "single" in one}
    return (
        named,
        clips,
        {
            int(found[1])
            for name in named
            if (found := re.fullmatch("singer (\\d+) of emvd", name))
        },
    )


def of_a_test(word: str) -> bool:
    named, clips, singers = marked()
    if word.lower() in named or any(
        (
            re.search(
                rf"round-{re.escape(number)}(?!\d).*(?<![a-z0-9])"
                rf"{re.escape(clip)}(?![a-z0-9])",
                word,
                re.I,
            )
            for number, clip in clips
        )
    ):
        return True
    numbers = {int(number) for number in NUMBER.findall(word)}
    return bool(SET.search(word)) and (not numbers or bool(numbers & singers))


def kept_voices(rows) -> list[str]:
    return sorted(set(filter(of_a_test, words_in(rows))))
