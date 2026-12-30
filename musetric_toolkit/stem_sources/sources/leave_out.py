from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.sources.table import BAND, lines_of
from musetric_toolkit.stem_training.examples import (
    Recipe,
    chances,
    held_by,
    shares_by_count,
)

HERE = STEM_PROJECT / "tools" / "sources"
LEADS = ("dry_lead", "voices")
AXES = ("holds", "manner", "voice", "language", "style")
UNTOLD = "not told"


def read(path: Path) -> list | dict:
    return json.loads(path.read_text(encoding="utf-8"))


def over(rows: list[dict], line: float) -> set[tuple[str, str]]:
    return {
        (row["song"], row["voice"])
        for row in rows
        if row["noise_db"] is not None and row["noise_db"] > line
    }


def without(songs: list[dict], noisy: set[tuple[str, str]]) -> list[dict]:
    kept = []
    for song in songs:
        stems = {
            name: stem
            for name, stem in song["stems"].items()
            if (song["song"], name) not in noisy
        }
        if any(name in stems for name in LEADS):
            kept.append({**song, "stems": stems})
    return kept


def shares(songs: list[dict], recipe: Recipe) -> dict[str, float]:
    return dict(
        zip(
            (song["song"] for song in songs),
            chances(songs, shares_by_count(songs, recipe)),
            strict=False,
        )
    )


def told_of(song: dict, axis: str, told: dict[str, dict]) -> str:
    return (
        held_by(song)
        if axis == "holds"
        else told.get(song["song"], {}).get(axis, UNTOLD)
    )


def by_kind(
    songs: list[dict], drawn: dict[str, float], axis: str, told: dict[str, dict]
) -> dict[str, list[float]]:
    out = defaultdict(lambda: [0, 0.0])
    for song in songs:
        kind = out[told_of(song, axis, told)]
        kind[0], kind[1] = (kind[0] + 1, kind[1] + 100 * drawn[song["song"]])
    return out


def minutes(rows: list[dict]) -> float:
    return round(sum(row["sung_whole_s"] for row in rows) / 60, 1)


def proposal(
    line: float,
    songs: list[dict],
    rows: list[dict],
    told: dict[str, dict],
    recipe: Recipe,
) -> dict:
    noisy = over(rows, line)
    kept = without(songs, noisy)
    stays = {(song["song"], name) for song in kept for name in song["stems"]}
    before, after = (shares(songs, recipe), shares(kept, recipe))
    names = {song["song"] for song in kept}
    gone = [song for song in songs if song["song"] not in names]

    def singers(some: list[dict]) -> set[str]:
        return {
            told.get(song["song"], {}).get("singer", song["singer"]) for song in some
        }

    def of(some: list[dict]) -> list[dict]:
        return [
            {
                "song": row["song"],
                "voice": row["voice"],
                "noise_db": row["noise_db"],
                "sung_s": row["sung_whole_s"],
                "kind": row["kind"],
                **{
                    axis: told.get(row["song"], {}).get(axis, UNTOLD)
                    for axis in ("singer", *AXES[1:])
                },
            }
            for row in some
        ]

    loud = sorted(
        (row for row in rows if (row["song"], row["voice"]) in noisy),
        key=lambda row: -row["noise_db"],
    )
    dragged = [row for row in rows if (row["song"], row["voice"]) not in stays | noisy]
    axes = {}
    for axis in AXES:
        was, now = (
            by_kind(songs, before, axis, told),
            by_kind(kept, after, axis, told),
        )
        axes[axis] = {
            kind: {
                "songs": [count, now[kind][0]],
                "share": [round(share, 1), round(now[kind][1], 1)],
            }
            for kind, (count, share) in sorted(
                was.items(), key=lambda item: -item[1][0]
            )
        }
    return {
        "line_db": line,
        "voices": [len(loud), minutes(loud)],
        "songs": [len(songs), len(kept)],
        "share_of_the_examples": round(
            100 * sum(before[song["song"]] for song in gone), 1
        ),
        "leave_out": of(loud),
        "go_with_their_lead": of(dragged),
        "bands_that_can_stay": [song["song"] for song in gone if BAND in song["stems"]],
        "bands_that_need_a_look": [song["song"] for song in gone if song.get("away")],
        "singers_that_vanish": sorted(singers(songs) - singers(kept)),
        "kinds": axes,
        "roles": {
            name: {
                "voices": [
                    sum(name in song["stems"] for song in some)
                    for some in (songs, kept)
                ],
                "minutes": [
                    minutes([row for row in rows if row["voice"] == name]),
                    minutes(
                        [
                            row
                            for row in rows
                            if (row["song"], name) in stays and row["voice"] == name
                        ]
                    ),
                ],
            }
            for name in ("dry_lead", "voices", "double_harmony", "backing")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "what the learning would lose without the voices whose "
            "own noise is loud; a proposal, no list for a training"
        )
    )
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--told", type=Path, default=HERE.parent / "train" / "outlook.json"
    )
    parser.add_argument(
        "--by-ear",
        type=Path,
        default=HERE / "left-out-by-ear.json",
        help="songs that leave by the listener's ear, with the reason",
    )
    parser.add_argument("--lines", type=float, nargs="+", default=[-40.0, -45.0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    by_ear = [one for one in read(args.by_ear) if one["song"] not in plan["without"]]
    away = {*plan["without"], *(one["song"] for one in by_ear)}
    songs = [song for song in read(args.songs) if song["song"] not in away]
    learned = {song["song"] for song in songs}
    rows = [row for row in lines_of(args.table) if row["song"] in learned]
    told = {
        recording["song"]: recording
        for recording in read(args.told)["recordings"]
        if recording.get("song")
    }
    recipe = Recipe(**plan["recipe"])
    out = {
        "what": "a proposal, not to be read by any training",
        "already_withheld": plan["without"],
        "leave_by_ear": by_ear,
        "noise_not_known": of_unknown(rows),
        "lines": [proposal(line, songs, rows, told, recipe) for line in args.lines],
    }
    args.out.write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for one in out["lines"]:
        emit(
            json.dumps(
                {
                    key: one[key]
                    for key in (
                        "line_db",
                        "voices",
                        "songs",
                        "share_of_the_examples",
                        "singers_that_vanish",
                        "roles",
                    )
                },
                ensure_ascii=False,
            )
        )


def of_unknown(rows: list[dict]) -> dict:
    unknown = [row for row in rows if row["noise_db"] is None]
    return {
        "minutes": minutes(unknown),
        "voices": [f"{row['song']}/{row['voice']}" for row in unknown],
    }


if __name__ == "__main__":
    main()
