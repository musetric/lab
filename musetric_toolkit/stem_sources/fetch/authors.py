from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "fetch"
SHUT = ("forbids", "held")
UNKNOWN = ("no site found",)
OPEN = ("critical but free", "read and nothing found")
PARTS = {"voices": "voice", "band": "band"}
NOBODY = ("page", "not named")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plain(name: str) -> str:
    return name.lower().replace("_", " ")


def entries(table: list[dict]) -> dict[str, dict]:
    return {
        plain(name): entry
        for entry in table
        for name in (entry["author"], *entry.get("also", ()))
    }


def people_of(
    songs: list[dict], alone: dict | None = None
) -> dict[str, dict[str, set[str]]]:
    people = defaultdict(lambda: defaultdict(set))
    for song in songs:
        for part, kind in PARTS.items():
            for name in song["heard"][part]:
                people[name][song["song"]].add(kind)
    if alone:
        for part, who in (("voices", "singer"), ("solos", "player")):
            for row in alone[part]:
                if row.get(who) and row[who] not in NOBODY:
                    people[row[who]][row["name"]].add("alone")
    return people


def rows_of(
    table: list[dict], people: dict[str, dict[str, set[str]]]
) -> tuple[list[tuple[dict, dict[str, set[str]]]], dict[str, dict[str, set[str]]]]:
    known, rows, missing = (entries(table), {}, {})
    for name, of in people.items():
        entry = known.get(plain(name))
        if entry is None:
            missing[name] = of
            continue
        songs = rows.setdefault(entry["author"], (entry, defaultdict(set)))[1]
        for song, parts in of.items():
            songs[song] |= parts
    return (
        sorted(
            rows.values(),
            key=lambda row: (
                (SHUT + OPEN + UNKNOWN).index(row[0]["state"]),
                plain(row[0]["author"]),
            ),
        ),
        missing,
    )


def named(of: dict[str, set[str]]) -> str:
    return ", ".join(
        (
            song if parts != {"band"} else f"{song} (band)"
            for song, parts in sorted(of.items())
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Say of everybody who is heard in the training list "
            "what they say about training, AI and data mining, by "
            "authors.json. Ends with an error if somebody has no "
            "entry there, or if somebody is heard who forbids it or "
            "is held. An author of whom no page of their own is "
            "known is no error: it is counted, to be weighed before "
            "a long run."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=HERE.parent / "train",
        help="the folder with songs.json and kinds.json",
    )
    parser.add_argument(
        "--alone",
        action="store_true",
        help="also the voices without a band and the solos of kinds.json",
    )
    arguments = parser.parse_args()
    rows, missing = rows_of(
        load(HERE / "authors.json"),
        people_of(
            load(arguments.train / "songs.json"),
            load(arguments.train / "kinds.json") if arguments.alone else None,
        ),
    )
    emit("| Author | Songs | State | Words |\n| --- | --- | --- | --- |")
    for entry, of in rows:
        words = "; ".join(
            f""""{said['quote']}" ({said['page']}, {said.get('said_on') or 'read ' + said['read_on']})"""  # noqa: E501
            for said in entry.get("words", ())
        )
        emit(f"| {entry['author']} | {named(of)} | {entry['state']} | {words} |")
    for state in SHUT + OPEN + UNKNOWN:
        emit(
            f"{state}: {sum((entry['state'] == state for entry, _ in rows))} authors, {len(set().union(*(of for entry, of in rows if entry['state'] == state)))} songs"  # noqa: E501
        )
    shut = [(entry, of) for entry, of in rows if entry["state"] in SHUT]
    for name, of in sorted(missing.items()):
        emit(f"no entry in authors.json: {name}: {named(of)}")
    for entry, of in shut:
        emit(f"{entry['state']} and still heard: {entry['author']}: {named(of)}")
    if missing or shut:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
