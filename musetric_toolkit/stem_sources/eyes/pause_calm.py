from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import pause_pieces, pauses
from musetric_toolkit.stem_sources.eyes.pauses import FRAMES
from musetric_toolkit.stem_sources.output import emit

SURE, LEAST_SECONDS = (0.55, 0.1)
EDGE, AFTER_VOICE = (6, 15)
OVER, SMOOTH, BREAK = ((10.0, 8.0, 6.5, 6.0, 6.0, 6.0), 5, 4)
TURN, LONG, LINES = (3.0, 100, 0.5)
STROKE, QUIETEST = (12.0, -75.0)
VOICED = ("voice", "tail", "consonant", "breath")


def quiet_runs(
    wide: np.ndarray, floor: np.ndarray, strokes: list[dict], first: int, last: int
) -> list[tuple[int, int]]:
    if last - first < SMOOTH:
        return []
    over = wide[first:last, 1:] - floor[1:]
    smooth = np.stack(
        [
            np.convolve(
                np.pad(line, SMOOTH // 2, mode="edge"),
                np.ones(SMOOTH) / SMOOTH,
                "valid",
            )
            for line in over.T
        ],
        1,
    )
    quiet = (smooth <= np.array(OVER)).all(1)
    for stroke in strokes:
        at = int(stroke["at"] * FRAMES) - first
        if stroke["over"] > STROKE and -BREAK <= at < last - first + BREAK:
            quiet[max(0, at - BREAK) : at + BREAK + 1] = False
    out = []
    for start, stop in pauses.runs(quiet):
        start, stop = (  # noqa: PLW2901
            first + start + (BREAK if start else 0),
            first + stop - (BREAK if stop < last - first else 0),
        )
        if stop - start >= LEAST_SECONDS * FRAMES:
            out.append((start, stop))
    return out


def why_not(wide: np.ndarray, lined: np.ndarray, first: int, last: int) -> str | None:
    loud = 10 * np.log10((10 ** (wide[first:last, 1:] / 10)).sum(1))
    if np.median(loud) < QUIETEST:
        return "made by the file"
    if (
        last - first <= LONG
        and abs(np.polyfit(np.arange(last - first), loud, 1)[0]) * (last - first) > TURN
    ):
        return "climbs or falls"
    if np.median(lined[first:last, 1:4], 0).max() > LINES:
        return "lines"
    return None


def calm_in(track: dict, rows: list[dict]) -> tuple[list[dict], dict]:
    wide, out, lost = (pause_pieces.in_wide(track["level"]), [], defaultdict(float))
    known = {}
    for before, row, after in zip(
        [None, *rows[:-1]], rows, [*rows[1:], None], strict=False
    ):
        if row["kind"] != "steady":
            continue
        start, stop = (round(place * FRAMES) for place in row["in"])
        if (start, stop) not in known:
            known[start, stop] = (
                pause_pieces.floors(wide, [(start, stop)], track["muted"])[0],
                pause_pieces.short_strokes(track["strokes"], start, stop),
            )
        floor, strokes = known[start, stop]
        first, last = (round(row[end] * FRAMES) for end in ("from", "to"))
        beside = [
            each["kind"] if each and each["pause"] == row["pause"] else "voice"
            for each in (before, after)
        ]
        first, last = (
            first + (AFTER_VOICE if beside[0] in VOICED else EDGE),
            last - EDGE,
        )
        if row["sure"] < SURE:
            lost["not sure"] += row["to"] - row["from"]
            continue
        found = quiet_runs(wide, floor, strokes, first, last)
        lost["moves or short"] += (
            row["to"]
            - row["from"]
            - sum((end - begin for begin, end in found)) / FRAMES
        )
        for begin, end in found:
            reason = why_not(wide, track["lined"], begin, end)
            if reason:
                lost[reason] += (end - begin) / FRAMES
                continue
            out.append(
                {
                    **row,
                    "from": begin / FRAMES,
                    "to": end / FRAMES,
                    "between": beside,
                    "db": round(
                        float(
                            np.median(
                                10 * np.log10((10 ** (wide[begin:end, 1:] / 10)).sum(1))
                            )
                        ),
                        1,
                    ),
                }
            )
    return (out, dict(lost))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Of the steady stretches of the map keep what a measure "
            "finds calm: near the floor, without strokes, lines, "
            "climb or fall, and away from the voice."
        )
    )
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    args = parser.parse_args()
    pauses.idle()
    tracks, all_lost = (defaultdict(list), defaultdict(float))
    for line in (args.folder / "map.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        tracks[row["song"], row["track"]].append(row)
    count = 0
    with (args.folder / "calm.jsonl").open("w", encoding="utf-8") as out:
        for (song, name), rows in tracks.items():
            kept, lost = calm_in(
                dict(np.load(args.folder / "frames" / f"{song}.{name}.npz")), rows
            )
            for row in kept:
                out.write(json.dumps(row) + "\n")
            count += len(kept)
            for reason, seconds in lost.items():
                all_lost[reason] += seconds
    emit(
        count,
        "calm stretches; minutes left out:",
        {
            reason: round(seconds / 60, 1)
            for reason, seconds in sorted(all_lost.items())
        },
    )


if __name__ == "__main__":
    main()
