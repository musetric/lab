from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

HEADPHONES = "headphones"
ASKED = ("noise", HEADPHONES)
CLEAN, NOT_KNOWN, NONE, SANG_ALONE = (
    "clean",
    "not known",
    "none",
    "sang alone, by the authors' account",
)
ANSWERS = (CLEAN, "not clean", NOT_KNOWN, "not asked", NONE, SANG_ALONE)
BY_SINGLE_SECONDS = "asked second by second"
ALONE_KEYS, NOTHING_THERE = (("source", "in_the_rests"), "nothing")
NOT_FOUND, LEAST_APART_DB = (re.compile("none nearer than (\\d+(?:\\.\\d+)?) dB"), 50.0)
NOT_FOUND_KEYS = ("apart_db", "not_read")
COUNTED_ANEW_FROM, TOLD_TOO_FAR = (
    "2026-12-30 15:08",
    "not known, its distance was told too far away",
)
KEYS = ("song", "stem", *ASKED, "of", "file", "how", "by", "at")
VOICES = ("dry_lead", "double_harmony", "backing", "voices")


def headphones_in(word: dict) -> str:
    answer = word[HEADPHONES]
    if answer == CLEAN or (answer == NONE and word["stem"] not in VOICES):
        return ""
    if answer == SANG_ALONE:
        return (
            ""
            if word["in_the_rests"] == NOTHING_THERE
            else f"{HEADPHONES}: {word['in_the_rests']} in the rests"
        )
    if NOT_FOUND.fullmatch(answer) and word["at"] < COUNTED_ANEW_FROM:
        return f"{HEADPHONES}: {TOLD_TOO_FAR}"
    if NOT_FOUND.fullmatch(answer):
        unread = [
            f"not known from {name}"
            for name, apart in word["apart_db"].items()
            if apart is None
        ]
        if not unread and min(word["apart_db"].values()) >= LEAST_APART_DB:
            return ""
        return ", ".join((f"{HEADPHONES}: {answer}", *unread))
    return f"{HEADPHONES}: {answer}"


def fault_of(word: dict | None) -> str:
    if word is None:
        return "no word"
    return ", ".join(
        fault
        for fault in (
            "" if word["noise"] == CLEAN else f"noise: {word['noise']}",
            headphones_in(word),
        )
        if fault
    )


def seconds_out(word: dict) -> float:
    ends, gone = (0.0, 0.0)
    for start, end in sorted(span[:2] for span in word.get("out", ())):
        gone, ends = (gone + max(0.0, end - max(start, ends)), max(ends, end))
    return gone


def strange_in(word: dict) -> list[str]:
    said, strange = (
        NOT_FOUND.fullmatch(word[HEADPHONES]),
        [f"{asked}: {word[asked]}" for asked in ASKED if word[asked] not in ANSWERS],
    )
    if word[HEADPHONES] == SANG_ALONE and (
        missing := [key for key in ALONE_KEYS if not word.get(key)]
    ):
        return [*strange, f"{SANG_ALONE}, but no {', '.join(missing)}"]
    if said is None or word["noise"] not in ANSWERS:
        return strange
    if missing := [key for key in NOT_FOUND_KEYS if key not in word]:
        return [f"{word[HEADPHONES]}, but no {', '.join(missing)}"]
    read = [apart for apart in word["apart_db"].values() if apart is not None]
    return (
        []
        if read and float(said[1]) == min(read)
        else [f"{word[HEADPHONES]}, but apart_db does not give this as its worst range"]
    )


def last_words(path: Path) -> dict[tuple[str, str], dict]:
    words = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        word = json.loads(line)
        if missing := [key for key in KEYS if key not in word]:
            raise ValueError(f"{path.name}, line {number}: no {', '.join(missing)}")
        if strange := strange_in(word):
            raise ValueError(
                f"{path.name}, line {number}: {', '.join(strange)}; allowed are {', '.join(ANSWERS)}, and for headphones 'none nearer than N dB' with {' and '.join(NOT_FOUND_KEYS)}"  # noqa: E501
            )
        words[word["song"], word["stem"]] = word
    return words


def without_a_word(
    files: Iterable[tuple[str, dict]], words: dict[str, dict]
) -> list[str]:
    return [
        f"{name} ({fault})"
        for name, pinned in files
        if (fault := fault_of(words.get(pinned["sha256"])))
    ]
