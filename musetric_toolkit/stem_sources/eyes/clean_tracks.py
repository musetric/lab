# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from musetric_toolkit.stem_sources.eyes import clean_floor, clean_sheets, pauses
from musetric_toolkit.stem_sources.eyes.clean_sheets import RATE
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "eyes"
ALL_W, TILE_W, HIGH, HEAD, TILES, ROWS = (760, 260, 130, 14, 4, 12)
FRAME, FALL_DB, FALLEN_DB, HEARD_DB, APART_S = (RATE // 100, 18.0, -78.0, -72.0, 4.0)
PLAYS_DB, REST_DB = (-30.0, -42.0)
SPAN_DB = clean_sheets.WHITE_DB - clean_sheets.BLACK_DB
clean_sheets.HEIGHT = HIGH
clean_sheets.ROWS_HZ = np.geomspace(40, 20000, HIGH)[::-1]


def one_channel(file: str) -> np.ndarray:
    wave, rate = clean_floor.read(pauses.DATA / file)
    if rate != RATE:
        same = int(np.gcd(rate, RATE))
        wave = clean_floor.resample_poly(wave, RATE // same, rate // same, axis=0)
    return wave.mean(1)


def cuts(wave: np.ndarray, loud: float) -> list[tuple[float, float]]:
    size = len(wave) // FRAME
    level = 10 * np.log10(
        np.square(wave[: size * FRAME].reshape(size, FRAME).astype("float64")).mean(1)
        / loud
        + 1e-14
    )
    before = np.stack([level[at : size - 9 + at] for at in range(5)]).min(0)
    after = np.stack([level[at : size - 9 + at] for at in range(7, 10)]).max(0)
    found = np.flatnonzero(
        (before - after > FALL_DB) & (after < FALLEN_DB) & (before > HEARD_DB - 14)
    )
    out = []
    for at in found:
        if not out or (at + 5) * FRAME / RATE - out[-1][0] > 0.3:
            out.append(((at + 5) * FRAME / RATE, float(before[at])))
    return out


def falls(wave: np.ndarray, loud: float) -> list[float]:
    size = len(wave) // (10 * FRAME)
    level = 10 * np.log10(
        np.square(wave[: size * 10 * FRAME].reshape(size, -1).astype("float64")).mean(1)
        / loud
        + 1e-14
    )
    out = []
    for at in range(5, size - 5):
        if (
            level[at] < REST_DB <= level[at - 1]
            and level[at - 5 : at].max() > PLAYS_DB
            and (level[at : at + 5].max() < REST_DB)
            and (not out or at / 10 - out[-1] > APART_S)
        ):
            out.append(at / 10)
    return out


def tile(
    wave: np.ndarray, at: float, seconds: float, loud: float, width: int, text: str
) -> Image.Image:
    clean_sheets.WIDTH = width
    image, start = clean_sheets.picture(wave, at, seconds, loud)
    whole = Image.new("RGB", (width, HIGH + HEAD), (24, 28, 34))
    whole.paste(image, (0, HEAD))
    ImageDraw.Draw(whole).text((2, 1), text or f"{start:.1f}", fill=(255, 255, 255))
    return whole


def drawn(task: tuple[dict, float]) -> tuple[Image.Image, dict]:
    pauses.idle()
    row, black = task
    clean_sheets.BLACK_DB, clean_sheets.WHITE_DB = (black, black + SPAN_DB)
    wave = one_channel(row["file"])
    loud, seconds = (pauses.noise.loudness(wave), len(wave) / RATE)
    steps = cuts(wave, loud)
    line = Image.new("RGB", (ALL_W + TILES * TILE_W, HIGH + HEAD), (24, 28, 34))
    line.paste(
        tile(
            wave,
            seconds / 2,
            seconds,
            loud,
            ALL_W,
            f"{row['song']} {row['stem'][-40:]} {seconds:.0f} s, rest {row['rest_db']} dB, {len(steps)} cuts",  # noqa: E501
        ),
        (0, 0),
    )
    hard = min(steps, key=lambda step: -step[1], default=None)
    ends = [at + 0.6 for at in falls(wave, loud)]
    places = [(hard[0], "cut ")] if hard else []
    room = TILES - len(places)
    chosen = [
        ends[round(index * (len(ends) - 1) / max(1, room - 1))]
        for index in range(min(room, len(ends)))
    ]
    places += [(at, "end ") for at in dict.fromkeys(chosen)]
    places += [
        (at, "soft ")
        for at in clean_sheets.soft_places(wave, loud, TILES - len(places), -84.0)
    ]
    for index, (at, word) in enumerate(places[:TILES]):
        line.paste(
            tile(wave, at, 2.4, loud, TILE_W, f"{word}{at:.1f}"),
            (ALL_W + index * TILE_W, 0),
        )
    return (
        line,
        {
            "song": row["song"],
            "stem": row["stem"],
            "file": row["file"],
            "rest_db": row["rest_db"],
            "cuts": len(steps),
            "cut_from_db": (
                round(float(np.median([level for _, level in steps])), 1)
                if steps
                else None
            ),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw single tracks: each whole, and beside it the "
            "places where its sound is cut off at once and the ends "
            "of its phrases, in the colours of clean_sheets."
        )
    )
    parser.add_argument(
        "rows", type=Path, help="lines with song, stem, file and rest_db"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--black",
        type=float,
        default=clean_sheets.BLACK_DB,
        help="black is a line of the spectrum so many dB from the loud part",
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    rows = [
        json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()
    ]
    lines, told = ([], [])
    with ProcessPoolExecutor(args.jobs) as pool:
        for line, words in pool.map(drawn, [(row, args.black) for row in rows]):
            lines.append(line)
            told.append(words)
            if len(lines) % ROWS == 0 or len(told) == len(rows):
                sheet = Image.new("RGB", (lines[0].width, ROWS * (HIGH + HEAD)))
                for at, some in enumerate(lines):
                    sheet.paste(some, (0, at * (HIGH + HEAD)))
                sheet.save(
                    args.out / f"{args.name}-{(len(told) - 1) // ROWS + 1:02d}.png"
                )
                lines = []
    for words in told:
        emit(json.dumps(words))


if __name__ == "__main__":
    main()
