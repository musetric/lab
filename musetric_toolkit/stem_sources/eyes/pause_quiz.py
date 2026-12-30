from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from musetric_toolkit.stem_sources.eyes import close_up, pauses
from musetric_toolkit.stem_sources.output import emit

WIDTH, HEIGHT, COLUMNS, ROWS = (322, 128, 4, 7)
BESIDE, LEAST, MOST = (0.35, 0.9, 3.0)


def around(piece: dict) -> tuple[float, float]:
    long = piece["to"] - piece["from"]
    beside = max(BESIDE, (LEAST - long) / 2)
    if long + 2 * beside <= MOST:
        return (max(0.0, piece["from"] - beside), piece["to"] + beside)
    return (max(0.0, piece["from"] - BESIDE), max(0.0, piece["from"] - BESIDE) + MOST)


def drawn(pieces: list[dict], first: int, out: Path) -> None:
    tiles = []
    for index, piece in enumerate(pieces):
        start, end = around(piece)
        tiles.append(
            close_up.tile(
                pauses.DATA / piece["file"],
                start,
                end,
                str(first + index),
                [(piece["from"], piece["to"])],
                piece["loud_db"],
                WIDTH,
                HEIGHT,
                [(piece["from"], piece["to"], "")],
            )
        )
    close_up.sheet(tiles, COLUMNS).save(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw pieces of pauses as numbered sheets without a "
            "name of song or kind, so that eyes can judge them "
            "before the key is opened."
        )
    )
    parser.add_argument(
        "pieces",
        type=Path,
        help="lines with song, track, file, from, to, loud_db and a group to draw from",
    )
    parser.add_argument("--each", type=int, default=30, help="how many of every group")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the folder of the sheets; the key goes there as key.json",
    )
    args = parser.parse_args()
    pauses.idle()
    draw, groups = (random.Random(args.seed), {})  # noqa: S311
    for line in args.pieces.read_text(encoding="utf-8").splitlines():
        piece = json.loads(line)
        groups.setdefault(piece["group"], []).append(piece)
    lot = []
    for name in sorted(groups):
        songs = {}
        for piece in groups[name]:
            songs.setdefault(piece["song"], []).append(piece)
        chosen, order = ([], sorted(songs))
        draw.shuffle(order)
        while len(chosen) < min(args.each, len(groups[name])):
            for song in order:
                if songs[song] and len(chosen) < args.each:
                    chosen.append(songs[song].pop(draw.randrange(len(songs[song]))))
        lot += chosen
    draw.shuffle(lot)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "key.json").write_text(json.dumps(lot), encoding="utf-8")
    each = COLUMNS * ROWS
    for sheet in range(0, len(lot), each):
        drawn(
            lot[sheet : sheet + each],
            sheet + 1,
            args.out / f"sheet-{sheet // each + 1:02d}.png",
        )
    emit(len(lot), "pieces,", (len(lot) + each - 1) // each, "sheets")


if __name__ == "__main__":
    main()
