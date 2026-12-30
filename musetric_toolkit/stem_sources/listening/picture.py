# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

RATE = 44100
WINDOW = 4096
LOW_HZ, HIGH_HZ = (40, 16000)
WIDTH, HEIGHT, LEFT, GAP, FOOT = (1500, 170, 46, 18, 16)
RANGE_DB = 80
LIFT_DB = 6
DIFFERENCE_DB = 24
AUDIBLE_DB = 65
MARKS_HZ = (50, 100, 200, 500, 1000, 2000, 5000, 10000)
STEPS_SECONDS = (0.5, 1, 2, 5, 10, 15, 30, 60)
MOST_MARKS = 16
HEAT = (
    (0, 0, 4),
    (40, 11, 84),
    (101, 21, 110),
    (159, 42, 99),
    (212, 72, 66),
    (245, 125, 21),
    (250, 193, 39),
    (252, 255, 164),
)
ONLY_FIRST, ONLY_SECOND = ((255, 120, 60), (70, 160, 255))


def read(paths: str, start: float, end: float | None) -> np.ndarray:
    first, last = (round(start * RATE), None if end is None else round(end * RATE))
    waves = []
    for path in paths.split("+"):
        wave, rate = sf.read(
            path, dtype="float32", always_2d=True, start=first, stop=last
        )
        if rate != RATE:
            raise SystemExit(f"{path}: {rate} Hz")
        waves.append(wave.mean(1))
    shortest = min(map(len, waves))
    return sum(wave[:shortest] for wave in waves)


def spectrum(wave: np.ndarray) -> np.ndarray:
    hop = max(1, min(WINDOW // 4, len(wave) // (WIDTH * 2)))
    padded = np.pad(wave, WINDOW // 2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::hop]
    shape = np.hanning(WINDOW).astype("float32")
    edges = np.geomspace(LOW_HZ, HIGH_HZ, HEIGHT + 1) * WINDOW / RATE
    columns = np.linspace(0, len(windows), WIDTH + 1).astype(int)
    out = np.zeros((HEIGHT, WIDTH), dtype="float32")
    for x in range(WIDTH):
        part = windows[columns[x] : max(columns[x + 1], columns[x] + 1)]
        power = (np.abs(np.fft.rfft(part * shape, axis=1)) ** 2).mean(0)
        total = np.concatenate([[0], np.cumsum(power)])
        at = np.interp(edges, np.arange(len(total)), total)
        out[:, x] = np.diff(at) / np.diff(edges)
    return 10 * np.log10(out[::-1] + 1e-12)


def heat(level: np.ndarray, top: float) -> np.ndarray:
    place = np.clip((level - top + RANGE_DB) / RANGE_DB, 0, 1) * (len(HEAT) - 1)
    return np.stack(
        [
            np.interp(place, range(len(HEAT)), [colour[channel] for colour in HEAT])
            for channel in range(3)
        ],
        -1,
    ).astype("uint8")


def difference(first: np.ndarray, second: np.ndarray, top: float) -> np.ndarray:
    ahead = uniform_filter(first - second, 3)
    heard = np.clip((np.maximum(first, second) - top + AUDIBLE_DB) / AUDIBLE_DB, 0, 1)
    strength = np.clip(np.abs(ahead) / DIFFERENCE_DB, 0, 1) * np.sqrt(heard)
    colour = np.where((ahead > 0)[..., None], ONLY_FIRST, ONLY_SECOND)
    return (colour * strength[..., None]).astype("uint8")


def clock(time: float) -> str:
    return (
        f"{int(time) // 60}:{time % 60:04.1f}"
        if time % 1
        else f"{int(time) // 60}:{int(time) % 60:02d}"
    )


def sheet(
    rows: list[tuple[str, np.ndarray]], start: float, seconds: float
) -> Image.Image:
    font = ImageFont.load_default(12)
    image = Image.new(
        "RGB", (LEFT + WIDTH, len(rows) * (HEIGHT + GAP) + FOOT), (18, 22, 27)
    )
    draw = ImageDraw.Draw(image)
    step = next(
        (step for step in STEPS_SECONDS if seconds / step <= MOST_MARKS),
        STEPS_SECONDS[-1],
    )
    marks = np.arange(np.ceil(start / step) * step, start + seconds, step)
    for index, (name, picture) in enumerate(rows):
        top = index * (HEIGHT + GAP) + GAP
        draw.text((LEFT, top - 15), name, (230, 230, 230), font)
        image.paste(Image.fromarray(picture), (LEFT, top))
        for pitch in MARKS_HZ:
            y = top + HEIGHT * (1 - np.log(pitch / LOW_HZ) / np.log(HIGH_HZ / LOW_HZ))
            draw.text(
                (2, y - 7),
                f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
                (150, 160, 170),
                font,
            )
            draw.line((LEFT - 5, y, LEFT, y), (150, 160, 170))
        for time in marks:
            x = LEFT + (time - start) / seconds * WIDTH
            draw.line((x, top + HEIGHT, x, top + HEIGHT + 3), (200, 200, 200))
    for time in marks:
        draw.text(
            (LEFT + (time - start) / seconds * WIDTH - 10, image.height - FOOT),
            clock(time),
            (200, 200, 200),
            font,
        )
    return image


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw the spectrograms of several tracks under each "
            "other, all at one scale, and where wanted the "
            "difference of two of them: orange is what only the "
            "first holds, blue what only the second holds."
        )
    )
    parser.add_argument(
        "--row",
        action="append",
        required=True,
        help=(
            "name=file, or name=file+file for the sum of several; "
            "one for each spectrogram"
        ),
    )
    parser.add_argument(
        "--difference", action="append", default=[], help="name,name of two rows"
    )
    parser.add_argument(
        "--scale-by",
        help="the row whose loudest cell sets the scale (default: the loudest of all)",
    )
    parser.add_argument(
        "--lift",
        type=float,
        default=0,
        help="draw everything by so many dB brighter, to see what is quiet",
    )
    parser.add_argument("--from", dest="start", type=float, default=0)
    parser.add_argument("--to", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    waves = {
        name: read(paths, args.start, args.to)
        for name, paths in (row.split("=", 1) for row in args.row)
    }
    levels = {name: spectrum(wave) for name, wave in waves.items()}
    top = (
        (
            levels[args.scale_by]
            if args.scale_by
            else np.concatenate(list(levels.values()))
        ).max()
        - LIFT_DB
        - args.lift
    )
    rows = [(name, heat(level, top)) for name, level in levels.items()]
    for pair in args.difference:
        first, second = pair.split(",")
        rows.append(
            (
                f"orange: only in {first}, blue: only in {second}",
                difference(levels[first], levels[second], top),
            )
        )
    sheet(rows, args.start, len(next(iter(waves.values()))) / RATE).save(args.out)


if __name__ == "__main__":
    main()
