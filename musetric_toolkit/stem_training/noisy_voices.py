from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.manifest import CATALOG, say, setting

if TYPE_CHECKING:
    from collections.abc import Collection

HERE = CATALOG
NOISY = HERE / "noisy_voices.json"
OWNERS_WORD = "the owner's word"
MARKS = HERE.parent / "rounds" / "noise_marks.json"
NO_NOISE = ("headphones",)
MEASURES = {
    "steady": "found: a sound that stands still",
    "old": "found: a line or a floor",
}
BETWEEN = "found: a steady hiss between the words"


def why_noisy(
    songs: list[dict],
    measured: list[dict],
    marks: list[dict],
    standing: set[tuple[str, str]] = frozenset(),
    taken_back: Collection[tuple[str, str]] = (),
) -> dict[str, dict[str, list[str]]]:
    rows, said = (
        {(row["song"], row["track"]): row for row in measured},
        defaultdict(list),
    )
    voices = {
        song["song"]: [stem for stem in song["stems"] if stem != "instrumental"]
        for song in songs
    }
    for mark in marks:
        kinds = [kind for kind in mark["kinds"] if kind not in NO_NOISE]
        of = voices.get(mark["song"], [])
        for stem in (
            [mark["track"]]
            if mark["track"] in of
            else of if kinds and mark["track"] != "instrumental" else []
        ):
            said[mark["song"], stem] += [f"{OWNERS_WORD}: {kind}" for kind in kinds]
    told = {}
    for name, stems in voices.items():
        told[name] = {}
        for stem in stems:
            row = rows.get((name, stem))
            found = (
                ["not measured"]
                if not row or not row["seen"]
                else [words for key, words in MEASURES.items() if row[key]]
            )
            if (
                len(found) == 1
                and row
                and row["seen"]
                and row["judged"]
                and row["none"]
            ) or (name, stem) in taken_back:
                found = []
            found += (
                [f"{OWNERS_WORD}: steady"]
                if row and row["word"] and (not said[name, stem])
                else []
            )
            found += [BETWEEN] if (name, stem) in standing else []
            told[name][stem] = sorted(set(said[name, stem] + found))
    return told


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Which voices of the list hold a noise of their own, by the owner's "
            "marks and by the measures of the noise audit. Where the owner heard "
            "the whole voice in headphones and named no noise, one measure alone "
            "does not outweigh that word. Over the others alone a noise is laid "
            f"and asked for. Writes {NOISY.name}; an empty list means that nobody "
            "and nothing names a noise."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument(
        "--measured", type=Path, required=True, help="taught.json of the noise audit"
    )
    parser.add_argument(
        "--between",
        type=Path,
        help=(
            "rows of between_words.py; a voice whose hiss stands "
            "between the words counts as noisy whatever else is "
            "said of it"
        ),
    )
    args = parser.parse_args(argv)
    songs, measured, marks = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.list, args.measured, MARKS)
    )
    standing = (
        {
            (row["song"], row["stem"])
            for row in map(
                json.loads, args.between.read_text(encoding="utf-8").splitlines()
            )
            if row["stands"]
        }
        if args.between
        else set()
    )
    taken_back = {
        (song, track)
        for song, tracks in setting(
            "noisy_voices",
            "taken back",
            "the voices whose measures a closer look found wrong, with the reason",
        ).items()
        for track in tracks
    }
    told = why_noisy(songs, measured, marks, standing, taken_back)
    NOISY.write_text(
        "{\n"
        + ",\n".join(
            (
                f" {json.dumps(name)}: {json.dumps(stems)}"
                for name, stems in told.items()
            )
        )
        + "\n}\n",
        encoding="utf-8",
        newline="\n",
    )
    tracks = [why for stems in told.values() for why in stems.values()]
    say(
        f"{sum(not any(stems.values()) for stems in told.values())} of {len(told)} songs and {sum(not why for why in tracks)} of {len(tracks)} voices hold no noise that anybody names or finds"  # noqa: E501
    )


if __name__ == "__main__":
    main()
