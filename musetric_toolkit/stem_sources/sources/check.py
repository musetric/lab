from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from musetric_toolkit.stem_sources.output import emit

VOICED = ("breath", "consonant", "voice")
BESIDE, LEVEL_DB, LOUDER_DB, NEW_SHARE = (0.06, 6.0, 0.5, 0.001)


def lines_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def nearest(place: dict, rows: list[dict]) -> float:
    return min(
        (max(row["from"] - place["to"], place["from"] - row["to"]) for row in rows),
        default=9.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Holds the cleaned voices against the bars R1 to R5 of "
            "docs/clean-sources.md and says how many voices each "
            "bar kept as they were."
        )
    )
    parser.add_argument("--built", type=Path, required=True)
    parser.add_argument("--places", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument(
        "--checked",
        type=Path,
        required=True,
        help="what lists.py read back with the trainer's code",
    )
    args = parser.parse_args()
    sounds = defaultdict(list)
    for row in lines_of(args.map):
        if row["kind"] in VOICED:
            sounds[row["song"], row["track"]].append(row)
    places = {
        (row["song"], row["voice"]): row["places"] for row in lines_of(args.places)
    }
    voices, why, near, uneven, least = ([], Counter(), 0, 0, 9.0)
    for song in lines_of(args.built):
        for row in song["voices"]:
            voices.append(row)
            why.update(
                (what, one.split(":")[0])
                for what in ("headphones", "noise")
                for one in row[what].get("why_not", [])
            )
            for place in places.get((row["song"], row["voice"]), []):
                away = nearest(place, sounds[row["song"], row["voice"]])
                least = min(least, away)
                near += away < BESIDE - 0.002
                uneven += (
                    not place["why"].startswith("leak")
                    and place["over_db"] is not None
                    and (place["over_db"] > LEVEL_DB)
                )
    kept = {
        what: [row for row in voices if row[what]["rms_dbfs"] is not None]
        for what in ("headphones", "noise")
    }
    emit(
        "voices",
        len(voices),
        {what: len(rows) for what, rows in kept.items()},
        "kept as they were:",
        dict(why),
    )
    emit(
        "R1 at 24 bits",
        all(row["exact_24"] for row in voices),
        "as trained",
        all(row["exact_trained"] for row in voices),
        "songs read by the trainer's code",
        len(checked := lines_of(args.checked)),
        "not exact",
        [row["song"] for row in checked if not all(row.values())],
    )
    for what, rows in kept.items():
        emit(
            what,
            "R2 most louder",
            max((row[what]["louder_db"] for row in rows), default=0),
            "of",
            LOUDER_DB,
            "R3 most new cells",
            max((row[what]["new_cells"] for row in rows), default=0),
            "of",
            NEW_SHARE,
        )
    told = [
        (row["song"], row["voice"], source, both["source"], both["voice"])
        for row in kept["headphones"]
        for source, both in row["headphones"].get("follows", {}).items()
        if both["source"] is not None
    ]
    emit("R4 least over the voice", sorted(told, key=lambda one: one[3] - one[4])[:5])
    emit(
        "R5 places",
        sum(map(len, places.values())),
        "nearer to a sound of the voice than 60 ms:",
        near,
        "nearest",
        round(least, 3),
        "not level:",
        uneven,
    )


if __name__ == "__main__":
    main()
