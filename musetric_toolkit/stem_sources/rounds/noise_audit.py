from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "rounds"
ROUNDS = HERE.parents[1] / "rounds"
SONGS = HERE.parent / "train" / "songs.json"
MARKS = HERE / "noise_marks.json"
VOICES = ("dry_lead", "double_harmony", "backing", "voices", "voice")
STEADY = ("steady", "mains", "line", "rumble", "hiss")
EVENTS = ("click", "knock", "rustle", "event")
NOISES = (
    "steady hum or hiss",
    "noise from outside",
    "clicks, knocks, rustle",
    "something else",
)
SIDES = ("learning", "testing")
SUNG_BY = {"snowflake-harmony": "Madam Snowflake"}


def load(path: Path) -> list | dict:
    return json.loads(path.read_text(encoding="utf-8"))


def named(row: dict) -> list[str]:
    return row["heard"] if "heard" in row else row["answer"].split(" + ")


def judged(tables: list[dict]) -> tuple[dict[tuple[str, str], set[str]], list[dict]]:
    tracks, places = (defaultdict(set), [])
    for table in tables:
        for row in [*table["heard"], *table["places"]]:
            if "from" in row:
                places.append(
                    {
                        **{name: row[name] for name in ("song", "track", "from", "to")},
                        "heard": named(row),
                    }
                )
            elif row.get("where") == "whole track":
                tracks[row["song"], row["track"]].update(named(row))
    return (dict(tracks), places)


def source_of(song: str, singers: dict[str, str]) -> str:
    return singers.get(song, song)


def sides(
    names: list[str], marks: list[dict], singers: dict[str, str]
) -> dict[str, str]:
    kinds = defaultdict(set)
    for mark in marks:
        kinds[source_of(mark["song"], singers)].update(mark["kinds"])
    groups = defaultdict(list)
    for source in {source_of(name, singers) for name in names} | set(kinds):
        groups[
            bool(kinds[source] & set(EVENTS)),
            bool(kinds[source] & set(STEADY)),
            bool(kinds[source]),
        ].append(source)
    found = {}
    for group in sorted(groups):
        for index, source in enumerate(
            sorted(
                groups[group],
                key=lambda name: hashlib.sha256(name.encode()).hexdigest(),
            )
        ):
            found[source] = SIDES[index % 2]
    return found


def singers_of(songs: list[dict]) -> dict[str, str]:
    return {**SUNG_BY, **{song["song"]: song["singer"] for song in songs}}


def side_of_songs(songs: list[dict], marks: list[dict]) -> dict[str, str]:
    singers = singers_of(songs)
    drawn = sides(list(singers), marks, singers)
    return {
        name: drawn[source_of(name, singers)]
        for name in {*singers, *(mark["song"] for mark in marks)}
    }


def heard_tables() -> list[dict]:
    return [
        table
        for path in sorted(ROUNDS.glob("round-*/heard.json"))
        if isinstance((table := load(path)), dict) and "places" in table
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The owner's marks of noise, split by singer into a "
            "learning and a testing half, beside the tracks he has "
            "judged."
        )
    )
    parser.add_argument("--out", type=Path, help="write the marks with their half")
    args = parser.parse_args()
    songs, marks = (load(SONGS), load(MARKS))
    side = side_of_songs(songs, marks)
    tracks, places = judged(heard_tables())
    for half in SIDES:
        whole = {
            key: heard
            for key, heard in tracks.items()
            if side.get(key[0]) == half and key[1] in VOICES
        }
        emit(
            half,
            len({name for name, drawn in side.items() if drawn == half}),
            "songs;",
            len(whole),
            "tracks judged whole;",
            sum(side.get(row["song"]) == half for row in places),
            "places",
        )
        for kinds in (STEADY, EVENTS):
            rows = [
                mark
                for mark in marks
                if side[mark["song"]] == half and set(kinds) & set(mark["kinds"])
            ]
            emit(
                "  ",
                kinds[0],
                *sorted({f"{mark['song']}/{mark['track']}" for mark in rows}),
                sep="  ",
            )
        emit(
            "   judged, no noise named",
            *sorted(
                (
                    f"{song}/{track}"
                    for (song, track), heard in whole.items()
                    if not heard & set(NOISES)
                )
            ),
            sep="  ",
        )
    if args.out:
        args.out.write_text(
            json.dumps(
                [{**mark, "half": side[mark["song"]]} for mark in marks], indent=1
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
