# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import pause_pieces, pauses
from musetric_toolkit.stem_sources.eyes.pauses import CENTRES, FRAMES
from musetric_toolkit.stem_sources.locations import STEM_PROJECT

NAMES = STEM_PROJECT / "tools" / "eyes" / "pause_names.json"
SAME = {"mouth": "click", "music": "tail", "blow": "knock", "silent": "edit"}
NEAR = (
    "long",
    "level",
    "loudest",
    "slope",
    "over_deep",
    "over_low",
    "over_words",
    "over_middle",
    "over_bright",
    "over_hiss",
    "over_top",
    "lined_1",
    "lined_2",
    "lined_3",
    "stroke_over",
    "periodic",
    "behind",
)
STEPS, NOTHING = ((-2, -1, 1, 2), -99.0)
TREES, LEAF, SHARE = (800, 2, 0.3)
LEAST_SURE, WEAK, SHORT = (0.35, 0.5, 0.05)
BEHIND = (3, 6)
STANDS_OUT = 6.0


def behind(
    wide: np.ndarray, floor: np.ndarray, piece: dict, strokes: list[dict]
) -> float:
    inside = [
        stroke
        for stroke in strokes
        if piece["from"] - 0.02 <= stroke["at"] < piece["to"] + 0.02
    ]
    if not inside:
        return NOTHING
    at = int(max(inside, key=lambda stroke: stroke["db"])["at"] * FRAMES)
    after = wide[at + BEHIND[0] : at + BEHIND[1], 4:6]
    return float((after.mean(1) - floor[4:6].mean()).max()) if len(after) else NOTHING


def pitch_range(level: np.ndarray, floor: np.ndarray) -> list[int]:
    mean = 10 * np.log10(
        (10 ** (np.maximum(level, pause_pieces.LOWEST_DB) / 10)).mean(0)
    )
    out = np.flatnonzero(mean > floor + STANDS_OUT)
    if not len(out):
        out = np.flatnonzero(mean > mean.max() - 20)
    return [int(CENTRES[out[0]]), int(CENTRES[out[-1]])]


def beside(told: np.ndarray, names: list[str], pause: np.ndarray) -> np.ndarray:
    own, columns = (told[:, [names.index(name) for name in NEAR]], [told])
    for step in STEPS:
        moved, same = (np.roll(own, -step, 0), np.roll(pause, -step) == pause)
        same[: max(0, -step)] = False
        same[len(same) - max(0, step) :] = False
        columns.append(np.where(same[:, None], moved, NOTHING))
    return np.nan_to_num(np.concatenate(columns, 1)).astype("float32")


def forest(told: np.ndarray, kinds: np.ndarray, seed: int = 0):
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(
        TREES,
        min_samples_leaf=LEAF,
        max_features=SHARE,
        class_weight="balanced_subsample",
        bootstrap=True,
        random_state=seed,
        n_jobs=2,
    ).fit(told, kinds)


def settled(rows: list[dict]) -> list[dict]:
    rows = [dict(row) for row in rows]
    for before, row, after in zip(rows[:-2], rows[1:-1], rows[2:], strict=False):
        if (
            before["pause"] == row["pause"] == after["pause"]
            and before["kind"] == after["kind"]
            and (row["sure"] < WEAK)
            and (row["to"] - row["from"] <= SHORT + 1e-09)
        ):
            row["kind"] = before["kind"]
    return [
        {**row, "kind": row["kind"] if row["sure"] >= LEAST_SURE else "unknown"}
        for row in rows
    ]


def joined(rows: list[dict]) -> list[list[dict]]:
    out = []
    for row in rows:
        if (
            out
            and out[-1][-1]["pause"] == row["pause"]
            and (out[-1][-1]["kind"] == row["kind"])
        ):
            out[-1].append(row)
        else:
            out.append([row])
    return out


def with_behind(
    folder: Path, pieces: list[dict]
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    values, ranges, tracks = (np.full(len(pieces), NOTHING, "float32"), [], {})
    for index, piece in enumerate(pieces):
        tracks.setdefault((piece["song"], piece["track"]), []).append(index)
    ranges = [None] * len(pieces)
    for (song, name), rows in tracks.items():
        track = dict(np.load(folder / "frames" / f"{song}.{name}.npz"))
        wide, level, known = (
            pause_pieces.in_wide(track["level"]),
            track["level"].astype("float32"),
            {},
        )
        for index in rows:
            piece = pieces[index]
            start, stop = (round(place * FRAMES) for place in piece["in"])
            if (start, stop) not in known:
                known[start, stop] = (
                    pause_pieces.floors(wide, [(start, stop)], track["muted"])[0],
                    np.percentile(level[start:stop], 15, axis=0),
                    pause_pieces.short_strokes(track["strokes"], start, stop),
                )
            floor, fine, strokes = known[start, stop]
            first, last = (round(piece[end] * FRAMES) for end in ("from", "to"))
            values[index], ranges[index] = (
                behind(wide, floor, piece, strokes),
                pitch_range(level[first:last], fine),
            )
    return (values, ranges)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Name every piece of every pause with a forest that "
            "learned from pieces named by eye."
        )
    )
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    parser.add_argument("--names", type=Path, default=NAMES)
    parser.add_argument(
        "--out", type=Path, default=pauses.DATA / "eyes" / "pauses" / "map.jsonl"
    )
    args = parser.parse_args()
    pauses.idle()
    pieces = [
        json.loads(line)
        for line in (args.folder / "pieces.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    kept = np.load(args.folder / "told.npz")
    names = [str(name) for name in kept["names"]] + ["behind"]
    values, ranges = with_behind(args.folder, pieces)
    numbers = {}
    pause = np.array(
        [
            numbers.setdefault(
                (piece["song"], piece["track"], piece["pause"]), len(numbers)
            )
            for piece in pieces
        ]
    )
    told = beside(np.concatenate([kept["told"], values[:, None]], 1), names, pause)
    place = {
        (piece["song"], piece["track"], round(piece["from"], 2)): index
        for index, piece in enumerate(pieces)
    }
    named = [
        row
        for row in json.loads(args.names.read_text(encoding="utf-8"))["pieces"]
        if row["kind"] != "unknown"
    ]
    rows = np.array(
        [place[row["song"], row["track"], round(row["from"], 2)] for row in named]
    )
    kinds = np.array([SAME.get(row["kind"], row["kind"]) for row in named])
    np.savez(
        args.folder / "learned.npz",
        told=told[rows],
        kinds=kinds,
        songs=np.array([row["song"] for row in named]),
    )
    model = forest(told[rows], kinds)
    chance = model.predict_proba(told)
    guessed = [
        {
            **piece,
            "pause": int(number),
            "kind": str(model.classes_[line.argmax()]),
            "sure": float(line.max()),
            "hz": hz,
            "db": float(row[names.index("level")]),
            "loudest": float(row[names.index("loudest")]),
        }
        for piece, number, line, hz, row in zip(
            pieces, pause, chance, ranges, kept["told"], strict=False
        )
    ]
    with args.out.open("w", encoding="utf-8") as out:
        for group in joined(settled(guessed)):
            long = np.array([row["to"] - row["from"] for row in group])
            whole = {
                key: group[0][key]
                for key in (
                    "song",
                    "track",
                    "file",
                    "loud_db",
                    "pause",
                    "in",
                    "kind",
                    "from",
                )
            }
            whole.update(
                to=group[-1]["to"],
                db=round(
                    float(np.average([row["db"] for row in group], weights=long)), 1
                ),
                loudest=round(max(row["loudest"] for row in group), 1),
                hz=[
                    min(row["hz"][0] for row in group),
                    max(row["hz"][1] for row in group),
                ],
                sure=round(
                    float(np.average([row["sure"] for row in group], weights=long)), 2
                ),
                pieces=len(group),
            )
            out.write(json.dumps(whole) + "\n")


if __name__ == "__main__":
    main()
