# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from musetric_toolkit.stem_sources.listening import picture
from musetric_toolkit.stem_sources.output import emit

RATE = 44100
WIDTH, LEFT, HEAD, FOOT, WAVE = (1500, 46, 20, 18, 46)
LOW_HZ, HIGH_HZ = (40, 16000)
MARKS_HZ = (50, 100, 200, 500, 1000, 2000, 5000, 10000)
STEPS_SECONDS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30)
MOST_MARKS = 22
SHORT_SECONDS = 0.6
WINDOWS = ((0, 300, 4096), (300, 1500, 2048), (1500, HIGH_HZ + 1, 512))
SHORT_WINDOWS = ((0, 300, 2048), (300, 1500, 1024), (1500, HIGH_HZ + 1, 256))
COLUMN_SECONDS = 0.01
PAGE_SECONDS, ROW_SECONDS = (30.0, 10.0)
SONG_HEIGHT, PAGE_HEIGHT, ROW_HEIGHT, PLACE_HEIGHT = (560, 240, 230, 560)
REACH_DB, PLACE_REACH_DB = (75, 62)
BRIGHTEST_DB = 40
SILENT = 0.0001
BACK, INK, FAINT, GREEN = (
    (18, 22, 27),
    (235, 235, 235),
    (165, 175, 185),
    (90, 200, 150),
)


def columns_of(seconds: float) -> int:
    return WIDTH * max(1, int(np.ceil(seconds / WIDTH / COLUMN_SECONDS)))


def level_of(wave: np.ndarray, start: float, end: float, height: int) -> np.ndarray:
    columns = columns_of(end - start)
    times = ((np.arange(columns) + 0.5) * (end - start) / columns + start) * RATE
    edges = np.geomspace(LOW_HZ, HIGH_HZ, height + 1)
    centres = np.sqrt(edges[:-1] * edges[1:])
    out = np.empty((height, WIDTH), "float32")
    for low, high, size in SHORT_WINDOWS if end - start <= SHORT_SECONDS else WINDOWS:
        rows = np.flatnonzero((centres >= low) & (centres < high))
        shape = np.hanning(size).astype("float32")
        padded, power = (np.pad(wave, size), [])
        for part in np.array_split(
            times.astype(int) + size // 2, max(1, columns // 1500)
        ):
            pieces = padded[
                np.minimum(part[:, None] + np.arange(size), len(padded) - 1)
            ]
            power.append(np.abs(np.fft.rfft(pieces * shape, axis=1)) ** 2)
        whole = (
            np.concatenate(power).reshape(WIDTH, columns // WIDTH, -1).mean(1)
            * 2
            / float((shape**2).sum())
            / RATE
        )
        total = (
            np.concatenate([np.zeros((WIDTH, 1)), np.cumsum(whole, axis=1)], axis=1)
            * RATE
            / size
        )
        wanted = edges[rows[0] : rows[-1] + 2] * size / RATE + 0.5
        below = np.floor(wanted).astype(int)
        at = total[:, below] + (total[:, below + 1] - total[:, below]) * (
            wanted - below
        )
        out[rows] = (np.diff(at, axis=1) / np.diff(edges[rows[0] : rows[-1] + 2])).T
    return 10 * np.log10(out[::-1] + 1e-20)


def clock(time: float, step: float) -> str:
    digits = 3 if step < 0.01 else 2 if step < 0.1 else 1 if step < 1 else 0
    return f"{int(time // 60)}:{time % 60:0{(3 + digits if digits else 2)}.{digits}f}"


def brightest(level: np.ndarray) -> float:
    return float(max(np.percentile(level, 99.5), level.max() - BRIGHTEST_DB))


def strip(
    wave: np.ndarray,
    start: float,
    end: float,
    height: int,
    reach: float,
    title: str,
    top: float | None = None,
) -> Image.Image:
    level = level_of(wave, start, end, height)
    top = brightest(level) if top is None else top
    place = np.clip((level - top + reach) / reach, 0, 1) * (len(picture.HEAT) - 1)
    colours = np.stack(
        [
            np.interp(
                place,
                range(len(picture.HEAT)),
                [colour[channel] for colour in picture.HEAT],
            )
            for channel in range(3)
        ],
        -1,
    )
    image = Image.new("RGB", (LEFT + WIDTH + 8, HEAD + height + WAVE + FOOT), BACK)
    draw, font, small = (
        ImageDraw.Draw(image),
        ImageFont.load_default(14),
        ImageFont.load_default(12),
    )
    image.paste(Image.fromarray(colours.astype("uint8")), (LEFT, HEAD))
    draw.text((LEFT, 1), title, INK, font)
    for pitch in MARKS_HZ:
        y = HEAD + height * (1 - np.log(pitch / LOW_HZ) / np.log(HIGH_HZ / LOW_HZ))
        draw.line((LEFT - 5, y, LEFT, y), FAINT)
        draw.text(
            (2, y - 7),
            f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
            FAINT,
            small,
        )
    heard = wave[max(0, round(start * RATE)) : round(end * RATE)]
    heard = np.pad(heard, (0, max(0, round((end - start) * RATE) - len(heard))))
    edges = np.linspace(0, max(1, len(heard) - 1), WIDTH + 1).astype(int)
    tall = (
        float(np.abs(heard).max()) + 1e-09
        if end - start > SHORT_SECONDS * 4
        else float(np.percentile(np.abs(heard), 97)) * 1.6 + 1e-09
    )
    middle = HEAD + height + 2 + WAVE / 2
    for x in range(WIDTH):
        part = np.clip(heard[edges[x] : edges[x + 1] + 1] / tall, -1, 1) * (
            WAVE / 2 - 2
        )
        draw.line((LEFT + x, middle - part.max(), LEFT + x, middle - part.min()), GREEN)
    step = next(
        (step for step in STEPS_SECONDS if (end - start) / step <= MOST_MARKS),
        STEPS_SECONDS[-1],
    )
    for time in np.arange(np.ceil(start / step - 1e-06) * step, end, step):
        x = LEFT + (time - start) / (end - start) * WIDTH
        draw.line((x, HEAD + height - 5, x, HEAD + height), INK)
        draw.text((x - 14, image.height - FOOT + 2), clock(time, step), FAINT, small)
    return image


def under(images: list[Image.Image]) -> Image.Image:
    whole = Image.new(
        "RGB", (images[0].width, sum(image.height for image in images)), BACK
    )
    top = 0
    for image in images:
        whole.paste(image, (0, top))
        top += image.height
    return whole


def pages_of(seconds: float) -> list[tuple[float, float]]:
    return [
        (start, min(start + PAGE_SECONDS, seconds))
        for start in np.arange(0, seconds, PAGE_SECONDS)
        if seconds - start > 0.5
    ]


def rows_of(start: float, end: float) -> list[tuple[float, float]]:
    return [
        (first, first + ROW_SECONDS)
        for first in np.arange(start, end, ROW_SECONDS)
        if end - first > 0.5
    ]


def read(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE:
        raise SystemExit(f"{path}: {rate} Hz")
    return wave.mean(1)


def loud(wave: np.ndarray, start: float, end: float) -> bool:
    return bool(
        np.abs(wave[round(start * RATE) : round(end * RATE)]).max(initial=0) > SILENT
    )


def ladder(task: tuple[str, Path, Path]) -> list[str]:
    name, path, out = task
    wave = read(path)
    seconds = len(wave) / RATE
    strip(wave, 0, seconds, SONG_HEIGHT, REACH_DB, f"{name}, the whole song").save(
        out / f"{name}-song.png"
    )
    drawn = [f"{name}-song.png"]
    for start, end in pages_of(seconds):
        if not loud(wave, start, end):
            continue
        images = [
            strip(
                wave,
                start,
                start + PAGE_SECONDS,
                PAGE_HEIGHT,
                REACH_DB,
                f"{name}, 30 s",
            )
        ]
        images += [
            strip(wave, first, last, ROW_HEIGHT, REACH_DB, f"{name}, 10 s")
            for first, last in rows_of(start, end)
            if loud(wave, first, last)
        ]
        drawn.append(f"{name}-{int(start):04d}.png")
        under(images).save(out / drawn[-1])
    return drawn


def asked(text: str) -> tuple[str, str, tuple[float, float] | None]:
    name, _, times = text.partition("@")
    song, _, track = name.rpartition(".")
    first, _, last = times.partition("-")
    return (song, track, (float(first), float(last)) if times else None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw a voice of our songs from afar and from near, "
            "with nothing but the spectrogram and the wave: the "
            "whole song, then for every 30 s one page with these 30 "
            "s and their three times 10 s. With @from-to one single "
            "place, down to hundredths of a second."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument(
        "wanted", nargs="+", help="song.track, or song.track@from-to in seconds"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    arguments = parser.parse_args()
    stems = {
        song["song"]: song["stems"]
        for song in json.loads(arguments.songs.read_text("utf-8"))
    }
    arguments.out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for text in arguments.wanted:
        song, track, place = asked(text)
        path = arguments.root / stems[song][track]["file"]
        if place is None:
            tasks.append((f"{song}.{track}", path, arguments.out))
            continue
        name = f"{song}.{track}-{place[0]:.2f}-{place[1]:.2f}.png"
        strip(
            read(path),
            *place,
            PLACE_HEIGHT,
            PLACE_REACH_DB,
            f"{song}.{track}, {place[1] - place[0]:.2f} s",
        ).save(arguments.out / name)
        emit(name)
    with ProcessPoolExecutor(arguments.workers) as pool:
        for drawn in pool.map(ladder, tasks):
            emit(*drawn, sep="\n", flush=True)


if __name__ == "__main__":
    main()
