from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.eyes import pause_pieces, pauses
from musetric_toolkit.stem_sources.eyes.pauses import FRAMES

MARGIN, SAME_STROKE = (0.02, 0.012)
NOTHING_BEHIND, SEEN = (10.0, 20.0)
AT_A_WORD, NEAR_THE_EDGE, FREE = (0.04, 0.5, 0.3)
BY_A_WORD, BEFORE_BREATH, IN_A_ROW, ROW, BY_A_CUT = (0.15, 0.08, 0.3, 5, 0.04)


def gathered(found: list[dict]) -> list[dict]:
    out = []
    for stroke in found:
        if out and stroke["at"] - out[-1]["at"] <= SAME_STROKE:
            out[-1]["over"][stroke["band"]] = max(
                out[-1]["over"][stroke["band"]], stroke["over"]
            )
            out[-1]["long"] = max(out[-1]["long"], stroke["long"])
        else:
            over = [0.0, 0.0, 0.0]
            over[stroke["band"]] = stroke["over"]
            out.append({"at": stroke["at"], "long": stroke["long"], "over": over})
    return out


def behind(wide: np.ndarray, floor: np.ndarray, at: float) -> float:
    after = wide[int(at * FRAMES) + 3 : int(at * FRAMES) + 6, 4:6]
    return float((after.mean(1) - floor[4:6].mean()).max()) if len(after) else 0.0


def away_from_words(at: float, rows: list[dict]) -> float:
    start, stop = rows[0]["in"]
    voiced = [
        (row["from"], row["to"])
        for row in rows
        if row["kind"] == "voice"
        or (
            row["kind"] == "consonant"
            and min(row["from"] - start, stop - row["to"]) < NEAR_THE_EDGE
        )
    ]
    return min(
        [at - start, stop - at]
        + [max(first - at, at - last, 0.0) for first, last in voiced]
    )


def kind_of(stroke: dict, rows: list[dict], muted: np.ndarray, near: int) -> str:
    at = stroke["at"]
    frame, reach = (int(at * FRAMES), int(BY_A_CUT * FRAMES))
    if muted[max(0, frame - reach) : frame + reach + 1].any():
        return "cut"
    if stroke["away"] < AT_A_WORD or (
        stroke["away"] < BY_A_WORD and stroke["behind"] >= NOTHING_BEHIND
    ):
        return "of a word"
    if any(
        row["kind"] == "breath" and row["from"] - BEFORE_BREATH < at < row["to"]
        for row in rows
    ):
        return "lips in a breath"
    kind = "click" if max(stroke["over"][1:]) > stroke["over"][0] else "knock"
    if kind == "click" and max(stroke["over"]) < SEEN:
        return "faint"
    if near >= ROW:
        return "rustle"
    return f"{kind} by a word" if stroke["away"] < FREE else kind


def of_track(track: dict, rows: list[dict]) -> list[dict]:
    wide, pauses_of, out = (pause_pieces.in_wide(track["level"]), defaultdict(list), [])
    for row in rows:
        pauses_of[tuple(row["in"])].append(row)
    for (start, stop), inside in pauses_of.items():
        first, last = (
            int(round(start * FRAMES)),  # noqa: RUF046
            int(round(stop * FRAMES)),  # noqa: RUF046
        )
        floor = pause_pieces.floors(wide, [(first, last)], track["muted"])[0]
        found = [
            stroke
            for stroke in gathered(
                pause_pieces.short_strokes(track["strokes"], first, last)
            )
            if start + MARGIN <= stroke["at"] <= stop - MARGIN
        ]
        times = np.array([stroke["at"] for stroke in found])
        for stroke in found:
            stroke["behind"], stroke["away"] = (
                behind(wide, floor, stroke["at"]),
                away_from_words(stroke["at"], inside),
            )
            near = int((np.abs(times - stroke["at"]) <= IN_A_ROW / 2).sum())
            whole = inside[0]
            out.append(
                {
                    "song": whole["song"],
                    "track": whole["track"],
                    "file": whole["file"],
                    "loud_db": whole["loud_db"],
                    "in": whole["in"],
                    "at": round(float(stroke["at"]), 4),
                    "long": round(float(stroke["long"]), 4),
                    "over": [round(float(value), 1) for value in stroke["over"]],
                    "behind": round(stroke["behind"], 1),
                    "near": near,
                    "away": round(float(stroke["away"]), 3),
                    "since": round(float(stroke["at"] - start), 3),
                    "until": round(float(stop - stroke["at"]), 3),
                    "db": round(
                        float(
                            10
                            * np.log10(
                                (
                                    10 ** (wide[int(stroke["at"] * FRAMES), 1:] / 10)
                                ).sum()
                            )
                        ),
                        1,
                    ),
                    "kind": kind_of(stroke, inside, track["muted"], near),
                }
            )
    return sorted(out, key=lambda row: row["at"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "List every single stroke of the pauses with what "
            "stands behind it and beside it, and name it by rule."
        )
    )
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    args = parser.parse_args()
    pauses.idle()
    tracks = defaultdict(list)
    for line in (args.folder / "map.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        tracks[row["song"], row["track"]].append(row)
    with (args.folder / "strokes.jsonl").open("w", encoding="utf-8") as out:
        for (song, name), rows in tracks.items():
            for stroke in of_track(
                dict(np.load(args.folder / "frames" / f"{song}.{name}.npz")), rows
            ):
                out.write(json.dumps(stroke) + "\n")


if __name__ == "__main__":
    main()
