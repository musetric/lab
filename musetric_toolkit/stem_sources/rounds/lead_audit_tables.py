from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

GRADES = ("strong", "weak: louder", "weak: tune", "")
LOUDER_DB = 3.0
UNISON_SHARE = 0.6
AS_IT_IS, LEVELLED = ("as it is", "at the lead's level")
KINDS = {"phrase": "one phrase", "stretch": "a stretch of up to 16 s"}
KEPT = (
    "voice",
    "grade",
    "margin_db",
    "seconds",
    "semitones",
    "unison",
    "votes",
    "starts_later",
    "ends_later",
)
CUTS: dict[str, Callable[[dict], bool]] = {
    "all": lambda row: True,
    "the lead 3 dB or more louder": lambda row: row["margin_db"] >= LOUDER_DB,
    "nearer than 3 dB, on other notes": lambda row: row["margin_db"] < LOUDER_DB
    and row["unison"] < UNISON_SHARE,
    "nearer than 3 dB, on the same notes": lambda row: row["margin_db"] < LOUDER_DB
    and row["unison"] >= UNISON_SHARE,
}


def short(clock: str) -> str:
    return clock[:-2]


def closest(phrase: dict) -> dict:
    return min(phrase["voices"], key=lambda voice: voice["margin_db"])


def grade_of(phrase: dict) -> str:
    return min((voice["grade"] for voice in phrase["voices"]), key=GRADES.index)


def with_voices(song: dict) -> list[dict]:
    return [phrase for phrase in song["phrases"] if phrase["voices"]]


def found_share(rows: list[dict], way: str) -> str:
    return f"{sum(row['found'][way] in GRADES[:3] for row in rows) / len(rows):.0%}"


def ungraded(songs: Iterable[dict], kind: str) -> list[dict]:
    return [
        row
        for song in songs
        for row in song["planted"]
        if row["kind"] == kind and (not row["before"])
    ]


def song_row(song: dict, planted: dict) -> str:
    phrases, rows = (with_voices(song), ungraded([planted], "phrase"))
    grades = Counter(map(grade_of, phrases))
    margins = [closest(phrase)["margin_db"] for phrase in phrases]
    cells = [song["id"], song["song"], len(song["phrases"]), len(phrases)]
    if phrases:
        least = min(phrases, key=lambda phrase: closest(phrase)["margin_db"])
        voice = closest(least)
        cells += [
            sum(margin < 0 for margin in margins),
            *(grades[grade] or "" for grade in GRADES[:3]),
            f"{voice['margin_db']:+.1f}, `{voice['voice']}`, {short(least['from'])}",
        ]
    else:
        cells += [""] * 5
    cells += [found_share(rows, way) if rows else "" for way in (AS_IT_IS, LEVELLED)]
    return f"| {' | '.join(map(str, cells))} |"


def show(args: argparse.Namespace) -> None:
    songs, planted = (
        json.loads(path.read_text("utf-8")) for path in (args.measured, args.planted)
    )
    kept = [
        {
            "id": song["id"],
            "song": song["song"],
            "leads": song["leads"],
            "phrases": [
                {
                    "from": short(phrase["from"]),
                    "to": short(phrase["to"]),
                    "lead": phrase["lead"],
                    "lead_over_all_others_db": phrase["lead_over_all_others_db"],
                    "voices": [
                        {key: voice[key] for key in KEPT} for voice in phrase["voices"]
                    ],
                }
                for phrase in with_voices(song)
            ],
        }
        for song in songs
    ]
    lines = ",\n".join(
        json.dumps(song, ensure_ascii=False, separators=(",", ":")) for song in kept
    )
    args.out.write_text(f"[\n{lines}\n]\n", "utf-8", newline="\n")
    emit(
        "| Song | | Phrases | Compared | Louder than the lead "
        "at all | strong | weak: louder | weak: tune | Smallest "
        "margin, dB | Swaps found | at one level |\n| --- | --- "
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: "
        "| ---: |"
    )
    for song, swaps in zip(songs, planted, strict=False):
        emit(song_row(song, swaps))
    every = [phrase for song in songs for phrase in with_voices(song)]
    clean = [
        phrase
        for song in songs
        if song["id"] not in args.unsettled
        for phrase in with_voices(song)
    ]
    for title, phrases in (("all", every), ("clean", clean)):
        margins = [closest(phrase)["margin_db"] for phrase in phrases]
        emit(
            f"\n{title}: {len(phrases)} phrases, grades {dict(Counter(map(grade_of, phrases)))}, louder at all {sum(margin < 0 for margin in margins)}, by {LOUDER_DB:g} dB {sum(margin <= -LOUDER_DB for margin in margins)}"  # noqa: E501
        )
    emit(
        "\n| Swapped | Of them | Swaps | Found | at one level "
        "|\n| --- | --- | ---: | ---: | ---: |"
    )
    for kind, name in KINDS.items():
        for cut, taken in CUTS.items():
            rows = list(filter(taken, ungraded(planted, kind)))
            emit(
                f"| {name} | {cut} | {len(rows)} | {found_share(rows, AS_IT_IS)} | {found_share(rows, LEVELLED)} |"  # noqa: E501
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Turn the output of lead_audit.py into the tables of "
            "rounds/lead-audit/README.md, printed, and into the "
            "JSON file beside it."
        )
    )
    parser.add_argument(
        "--measured",
        type=Path,
        required=True,
        help="what `lead_audit.py measure` wrote",
    )
    parser.add_argument(
        "--planted",
        type=Path,
        required=True,
        help="what `lead_audit.py plant` wrote, the same songs",
    )
    parser.add_argument(
        "--unsettled",
        nargs="+",
        default=[],
        metavar="ID",
        help="songs not called clean",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the JSON file to write"
    )
    return parser.parse_args()


if __name__ == "__main__":
    show(parse_args())
