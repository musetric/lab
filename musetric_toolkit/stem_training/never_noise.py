from __future__ import annotations

import itertools
import json
import math
import re
from functools import cache
from pathlib import Path, PurePosixPath

from musetric_toolkit.stem_training import held_seconds
from musetric_toolkit.stem_training.manifest import CATALOG, DATA
from musetric_toolkit.stem_training.review import GOOD, LOOKED_AT

PLACES = CATALOG / "never_noise.json"
LEAST_S, LEAST_ASKED_S = (0.35, 5.0)
OLD_PASSES = {("cleaner", f"all-{number}") for number in (1, 2, 3, 4)}
LAYER, ASKED_IN_RESTS = ("taken.flac", ("no_band_in_s", "no_beat_in_s"))


@cache
def listed() -> list[dict]:
    held = [
        {
            **dict(
                zip(
                    ("song", "track") if "." in row["voice"] else ("take",),
                    row["voice"].split("."),
                    strict=False,
                )
            ),
            "file": "",
            "pieces": [[row["from"], row["to"]]],
            "why": row["reason"],
        }
        for row in held_seconds.that_forbid(held_seconds.NOISE)
    ]
    return [*json.loads(PLACES.read_text(encoding="utf-8")), *held]


def folders_of(row: dict) -> tuple[str, ...]:
    return PurePosixPath(row["file"].replace("\\", "/")).with_suffix("").parts


def of_an_old_pass(row: dict) -> bool:
    folders = folders_of(row)
    return not OLD_PASSES.isdisjoint(itertools.pairwise(folders))


def uncounted(row: dict, looks: Path | None = None) -> bool:
    if PurePosixPath(row["file"].replace("\\", "/")).name != LAYER:
        return False
    looks = DATA / LOOKED_AT if looks is None else looks
    told = [
        look
        for line in (
            looks.read_text(encoding="utf-8").splitlines() if looks.exists() else []
        )
        if (look := json.loads(line)).get("notes_percent") is not None
        and look["sound"] == row.get("sha256")
    ]
    return (
        not told
        or told[-1]["verdict"] != GOOD
        or any((told[-1].get(name) or 0) < LEAST_ASKED_S for name in ASKED_IN_RESTS)
    )


def tracks_named(row: dict) -> set[tuple[str, str]]:
    named = (
        {(row["song"], row["track"])} if row.get("song") and row.get("track") else set()
    )
    song, _, track = row.get("noise", "").rpartition(": ")[2].partition(" ")
    folders = folders_of(row)
    return {
        *named,
        (song, track),
        *(
            (above.partition("-")[0], below)
            for above, below in itertools.pairwise(folders)
        ),
    }


def is_the_take(row: dict, take: str) -> bool:
    return bool(take) and any(
        re.search(f"(?<![A-Za-z0-9]){re.escape(take)}(?![A-Za-z0-9])", named)
        for named in (*folders_of(row), row.get("noise", ""))
    )


def never_in(row: dict, places: list[dict] | None = None) -> list[tuple[float, float]]:
    if of_an_old_pass(row) or uncounted(row):
        return [(0.0, math.inf)]
    named = tracks_named(row)
    return sorted(
        (
            (first, last)
            for place in (listed() if places is None else places)
            if place["file"] == row["file"]
            or (place.get("song"), place.get("track")) in named
            or is_the_take(row, place.get("take", ""))
            for first, last in place["pieces"]
        )
    )


def left_of(
    first: float, last: float, never: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    left = []
    for start, end in sorted(never):
        if start < last and end > first:
            left.append((first, start))
            first = max(first, end)
    return [(a, b) for a, b in (*left, (first, last)) if b - a >= LEAST_S - 1e-09]


def touched(row: dict, places: list[dict] | None = None) -> bool:
    return any(
        (
            start < row["to"] and end > row["from"]
            for start, end in never_in(row, places)
        )
    )


def without_never(rows: list[dict], places: list[dict] | None = None) -> list[dict]:
    return [
        part
        for row in rows
        for part in (
            [
                {**row, "from": first, "to": last}
                for first, last in left_of(
                    row["from"], row["to"], never_in(row, places)
                )
            ]
            if touched(row, places)
            else [row]
        )
    ]


def refuse_never(rows: list[dict], places: list[dict] | None = None) -> None:
    if wrong := [
        f"{row['file']} {row['from']:.2f} to {row['to']:.2f} s"
        for row in rows
        if touched(row, places)
    ]:
        raise SystemExit(
            f"never teaches noise, by {PLACES.name} or {held_seconds.PLACES.name}, as a layer of an old pass or as one whose notes nobody has counted: {', '.join(wrong)}"  # noqa: E501
        )
