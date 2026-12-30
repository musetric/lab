from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.eyes.pauses import RATE
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "eyes"
SIZE, HOP = (4096, 256)
HERTZ = np.fft.rfftfreq(SIZE, 1 / RATE)
WIDTH, HEIGHT, HEAD, COLUMNS, ROWS = (300, 170, 14, 6, 7)
BLACK_DB, WHITE_DB = (-96.0, -46.0)
STEP, SOFT_S, APART_S, SILENT = (1024, 0.15, 6.0, 1e-12)
COLOURS = np.array(
    [
        [0, 0, 0],
        [40, 15, 90],
        [130, 35, 110],
        [220, 80, 60],
        [252, 180, 60],
        [255, 255, 190],
    ],
    float,
)
ROWS_HZ = np.geomspace(40, 20000, HEIGHT)[::-1]


def soft_places(
    wave: np.ndarray, loud: float, count: int, from_db: float
) -> list[float]:
    size = len(wave) // STEP
    level = np.square(wave[: size * STEP].reshape(size, STEP).astype("float64")).mean(1)
    wide = max(1, round(SOFT_S * RATE / STEP))
    calm = np.convolve(level, np.ones(wide) / wide, "same")
    calm[level < SILENT] = np.inf
    calm[calm < loud * 10 ** (from_db / 10)] = np.inf
    edge = round(2 * RATE / STEP)
    calm[:edge] = calm[-edge:] = np.inf
    out = []
    while len(out) < count and np.isfinite(calm).any():
        at = int(np.argmin(calm))
        out.append(at * STEP / RATE)
        near = round(APART_S * RATE / STEP)
        calm[max(0, at - near) : at + near] = np.inf
    return sorted(out)


def picture(
    wave: np.ndarray, at: float, seconds: float, loud: float
) -> tuple[Image.Image, float]:
    start = max(0, round((at - seconds / 2) * RATE))
    part = np.pad(wave, SIZE)[
        start + SIZE // 2 : start + SIZE // 2 + round(seconds * RATE) + SIZE
    ]
    shape = np.hanning(SIZE) * np.sqrt(8 / 3)
    frames = np.lib.stride_tricks.sliding_window_view(part, SIZE)[::HOP]
    power = np.abs(np.fft.rfft(frames * shape)) ** 2 * 2 / SIZE**2 / loud
    lines = np.clip(np.searchsorted(HERTZ, ROWS_HZ), 0, len(HERTZ) - 1)
    high = np.append(lines[0], lines[:-1])
    mean = np.stack(
        [
            power[:, low : max(low + 1, top)].mean(1)
            for low, top in zip(lines, high, strict=False)
        ]
    )
    place = np.clip(
        (10 * np.log10(mean + 1e-16) - BLACK_DB) / (WHITE_DB - BLACK_DB), 0, 1
    ) * (len(COLOURS) - 1)
    below = np.minimum(place.astype(int), len(COLOURS) - 2)
    colour = COLOURS[below] + (place - below)[..., None] * (
        COLOURS[below + 1] - COLOURS[below]
    )
    return (
        Image.fromarray(colour.astype("uint8")).resize((WIDTH - 4, HEIGHT)),
        start / RATE,
    )


def drawn(task: tuple[dict, int, float, float]) -> list[Image.Image]:
    pauses.idle()
    row, count, seconds, from_db = task
    wave = sf.read(pauses.DATA / row["file"], dtype="float32", always_2d=True)[0].mean(
        1
    )
    loud = pauses.noise.loudness(wave)
    out = []
    for at in soft_places(wave, loud, count, from_db):
        tile = Image.new("RGB", (WIDTH, HEIGHT + HEAD), (24, 28, 34))
        image, start = picture(wave, at, seconds, loud)
        tile.paste(image, (0, HEAD))
        ImageDraw.Draw(tile).text(
            (2, 1), f"{row['song']} {row['stem']} {start:.1f}", fill=(255, 255, 255)
        )
        for hertz in (100, 1000, 10000):
            y = HEAD + int(np.argmin(np.abs(ROWS_HZ - hertz)))
            ImageDraw.Draw(tile).line((0, y, 5, y), fill=(90, 230, 230))
        out.append(tile)
    return out + [Image.new("RGB", (WIDTH, HEIGHT + HEAD), (24, 28, 34))] * (
        count - len(out)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw the softest places of stems, so bright that a "
            "noise 62 dB under the loud part can be seen as a haze. "
            "Black is a line of the spectrum 96 dB under the loud "
            "part, and a flat noise of that height is 62 dB under "
            "it as a whole."
        )
    )
    parser.add_argument("rows", type=Path, help="lines with song, stem and file")
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--places", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=1.6)
    parser.add_argument(
        "--from-db",
        type=float,
        default=-75.0,
        help=(
            "leave out what lies deeper than this under the loud "
            "part, fades and silence"
        ),
    )
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    rows = [
        json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        tiles = [
            tile
            for some in pool.map(
                drawn, [(row, args.places, args.seconds, args.from_db) for row in rows]
            )
            for tile in some
        ]
    for sheet, first in enumerate(range(0, len(tiles), COLUMNS * ROWS), 1):
        whole = Image.new("RGB", (COLUMNS * WIDTH, ROWS * (HEIGHT + HEAD)))
        for at, tile in enumerate(tiles[first : first + COLUMNS * ROWS]):
            whole.paste(tile, (at % COLUMNS * WIDTH, at // COLUMNS * (HEIGHT + HEAD)))
        whole.save(args.out / f"{args.name}-{sheet:02d}.png")
    emit(len(rows), "stems,", len(tiles), "tiles")


if __name__ == "__main__":
    main()
