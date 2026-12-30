# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from musetric_toolkit.stem_sources.listening import picture

if TYPE_CHECKING:
    from pathlib import Path

RATE = 44100
SIZES = ((0, 300, 4096), (300, 1500, 2048), (1500, 16000, 768))
LOW_HZ, HIGH_HZ, REACH_DB = (40, 16000, 60)
WIDTH, HEIGHT, TRACE, LEFT, HEAD, FOOT = (660, 200, 34, 30, 15, 14)
MARKS_HZ = (100, 200, 500, 1000, 2000, 5000, 10000)
LONGEST = 4.0
BACK, INK, FAINT = ((18, 22, 27), (230, 230, 230), (150, 160, 170))
STRIP = 13
COLOURS = {
    "breath": (90, 200, 250),
    "consonant": (120, 140, 255),
    "voice": (180, 120, 255),
    "tail": (140, 110, 170),
    "mouth": (110, 220, 200),
    "knock": (255, 120, 60),
    "click": (255, 90, 160),
    "rustle": (255, 190, 60),
    "blow": (230, 80, 60),
    "outside": (200, 160, 90),
    "steady": (110, 190, 110),
    "music": (250, 240, 90),
    "regular": (255, 215, 130),
    "edit": (200, 200, 200),
    "unknown": (120, 120, 120),
}


def close(
    wave: np.ndarray, start: float, end: float, width: int = WIDTH, height: int = HEIGHT
) -> np.ndarray:
    times = (
        np.linspace(start, end, width, endpoint=False) + (end - start) / width / 2
    ) * RATE
    edges = np.geomspace(LOW_HZ, HIGH_HZ, height + 1)
    centres, out = (
        np.sqrt(edges[:-1] * edges[1:]),
        np.empty((height, width), "float32"),
    )
    for low, high, size in SIZES:
        rows = np.flatnonzero((centres >= low) & (centres < high))
        shape = np.hanning(size).astype("float32")
        padded = np.pad(wave, size)
        pieces = padded[(times.astype(int) + size // 2)[:, None] + np.arange(size)]
        power = (
            np.abs(np.fft.rfft(pieces * shape, axis=1)) ** 2
            * 2
            / float((shape**2).sum())
            / RATE
        )
        total = (
            np.concatenate([np.zeros((width, 1)), np.cumsum(power, axis=1)], axis=1)
            * RATE
            / size
        )
        for row in rows:
            first, last = (
                edges[row] * size / RATE + 0.5,
                edges[row + 1] * size / RATE + 0.5,
            )
            places = np.arange(total.shape[1])
            out[row] = np.array(
                [
                    np.interp(last, places, line) - np.interp(first, places, line)
                    for line in total
                ]
            ) / (edges[row + 1] - edges[row])
    return 10 * np.log10(out[::-1] + 1e-20)


def trace(wave: np.ndarray, start: float, end: float, width: int) -> np.ndarray:
    edges = np.clip(np.linspace(start, end, width + 1) * RATE, 0, len(wave) - 1).astype(
        int
    )
    highest = (
        np.maximum.reduceat(np.abs(wave), edges[:-1]) if len(wave) else np.zeros(width)
    )
    return 20 * np.log10(highest + 1e-07)


def tile(  # noqa: C901
    path: Path,
    start: float,
    end: float,
    title: str,
    marks: list[tuple[float, float]] = (),
    loud_db: float | None = None,
    width: int = WIDTH,
    height: int = HEIGHT,
    pieces: list[tuple[float, float, str]] = (),
) -> Image.Image:
    font = ImageFont.load_default(11)
    before = max(0.0, start - 0.15)
    with sf.SoundFile(path) as file:
        end = min(end, len(file) / RATE)
        file.seek(round(before * RATE))
        wave = file.read(
            round((end + 0.15 - before) * RATE), dtype="float32", always_2d=True
        ).mean(1)
    level = close(wave, start - before, end - before, width, height)
    seconds, scale = (end - start, width / (end - start))
    inside = np.zeros(width, bool)
    for first, last in marks or [(start, end)]:
        inside[
            max(0, round((first - start) * scale) + 4) : max(
                1, round((last - start) * scale) - 4
            )
        ] = True
    top = (
        float(np.percentile(level[:, inside if inside.any() else slice(None)], 99.7))
        + 3
    )
    strip = STRIP if pieces else 0
    image = Image.new(
        "RGB", (LEFT + width + 6, HEAD + height + strip + TRACE + FOOT), BACK
    )
    draw = ImageDraw.Draw(image)
    place = np.clip((level - top + REACH_DB) / REACH_DB, 0, 1) * (len(picture.HEAT) - 1)
    image.paste(
        Image.fromarray(
            np.stack(
                [
                    np.interp(
                        place,
                        range(len(picture.HEAT)),
                        [colour[channel] for colour in picture.HEAT],
                    )
                    for channel in range(3)
                ],
                -1,
            ).astype("uint8")
        ),
        (LEFT, HEAD),
    )
    if loud_db is not None:
        edges = np.geomspace(LOW_HZ, HIGH_HZ, height + 1)
        sums = (
            10
            * np.log10((10 ** (level[::-1] / 10) * np.diff(edges)[:, None]).sum(0))[
                inside if inside.any() else slice(None)
            ]
            - loud_db
        )
        title += f"   middle {np.median(sums):.0f}, loudest {sums.max():.0f} dB"
    draw.text((LEFT, 0), title, INK, font)
    for pitch in MARKS_HZ:
        y = HEAD + height * (1 - np.log(pitch / LOW_HZ) / np.log(HIGH_HZ / LOW_HZ))
        draw.text(
            (0, y - 6),
            f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
            FAINT,
            font,
        )
        draw.line((LEFT - 4, y, LEFT, y), FAINT)
    for first, last, kind in pieces:
        x, to = (
            LEFT + min(max(0.0, (time - start) * scale), width)
            for time in (first, last)
        )
        draw.rectangle(
            (x, HEAD + height + 1, max(x + 2, to - 1), HEAD + height + strip - 1),
            COLOURS.get(kind.split(" ")[0], FAINT),
        )
        if to - x > 6 * len(kind):
            draw.text((x + 2, HEAD + height), kind, BACK, font)
    peaks, floor = (
        trace(wave, start - before, end - before, width),
        HEAD + height + strip + TRACE,
    )
    reference = loud_db if loud_db is not None else 0.0
    heights = np.clip((peaks - reference + 80) / 90, 0, 1) * (TRACE - 2)
    for x, tall in enumerate(heights):
        draw.line((LEFT + x, floor, LEFT + x, floor - tall), (90, 170, 120))
    step = 0.1 if seconds <= 1.2 else 0.5
    for time in np.arange(0, seconds, step):
        x = LEFT + time * scale
        draw.line((x, floor, x, floor + 3), INK)
        if step == 0.5 or round(time * 10) % 2 == 0:
            draw.text((x - 8, floor + 2), f"{time:.1f}", FAINT, font)
    for first, last in marks:
        for time in (first, last):
            x = LEFT + (time - start) * scale
            if LEFT <= x <= LEFT + width:
                draw.line((x, HEAD, x, HEAD + 10), (90, 230, 255), 2)
                draw.line((x, floor - 6, x, floor), (90, 230, 255), 2)
    return image


def sheet(tiles: list[Image.Image], columns: int = 2) -> Image.Image:
    width, height = (
        max(part.width for part in tiles),
        max(part.height for part in tiles),
    )
    rows = (len(tiles) + columns - 1) // columns
    whole = Image.new("RGB", (columns * width, rows * height), BACK)
    for index, part in enumerate(tiles):
        whole.paste(part, (index % columns * width, index // columns * height))
    return whole


def view(
    first: float,
    last: float,
    before: float = 0.3,
    after: float = 0.3,
    longest: float = LONGEST,
    at: float = 0.5,
) -> tuple[float, float]:
    if last - first + before + after <= longest:
        return (max(0.0, first - before), last + after)
    start = first - before + at * (last - first + before + after - longest)
    return (max(0.0, start), max(0.0, start) + longest)
