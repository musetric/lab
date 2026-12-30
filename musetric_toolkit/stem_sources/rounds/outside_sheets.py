# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import resample_poly

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.eyes.near import (
    BACK,
    FAINT,
    HIGH_HZ,
    INK,
    LEFT,
    LOW_HZ,
    RATE,
    WIDTH,
    level_of,
    picture,
)
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

HERE = STEM_PROJECT / "tools" / "rounds"
ROW_S, ROWS, RAW_HEIGHT, EVEN_HEIGHT, HEAD, FOOT = (10.0, 7, 78, 110, 16, 14)
RAW_REACH_DB, EVEN_DB = (70.0, (-4.0, 14.0))
MARKS_HZ = (100, 500, 2000, 8000)
BLUR = (1.2, 1.6)


def coloured(place: np.ndarray) -> Image.Image:
    steps = np.clip(place, 0, 1) * (len(picture.HEAT) - 1)
    return Image.fromarray(
        np.stack(
            [
                np.interp(
                    steps,
                    range(len(picture.HEAT)),
                    [colour[channel] for colour in picture.HEAT],
                )
                for channel in range(3)
            ],
            -1,
        ).astype("uint8")
    )


def rows_of(stretch: dict) -> list[tuple[float, float]]:
    count = max(1, round((stretch["to"] - stretch["from"]) / ROW_S))
    edges = np.linspace(stretch["from"], stretch["to"], count + 1)
    return list(itertools.pairwise(edges))


def strip(
    wave: np.ndarray,
    first: float,
    begin: float,
    end: float,
    usual: tuple[np.ndarray, np.ndarray],
    title: str,
) -> Image.Image:
    font = ImageFont.load_default(12)
    image = Image.new(
        "RGB", (LEFT + WIDTH + 4, HEAD + RAW_HEIGHT + 3 + EVEN_HEIGHT + FOOT), BACK
    )
    draw = ImageDraw.Draw(image)
    raw, even = (
        level_of(wave, begin - first, end - first, height)
        for height in (RAW_HEIGHT, EVEN_HEIGHT)
    )
    image.paste(
        coloured((raw - usual[0].max() + RAW_REACH_DB - 6) / RAW_REACH_DB), (LEFT, HEAD)
    )
    apart = gaussian_filter(even - usual[1][:, None], BLUR)
    image.paste(
        coloured((apart - EVEN_DB[0]) / (EVEN_DB[1] - EVEN_DB[0])),
        (LEFT, HEAD + RAW_HEIGHT + 3),
    )
    draw.text((LEFT, 1), title, INK, font)
    for pitch in MARKS_HZ:
        for top, height in ((HEAD, RAW_HEIGHT), (HEAD + RAW_HEIGHT + 3, EVEN_HEIGHT)):
            y = top + height * (1 - np.log(pitch / LOW_HZ) / np.log(HIGH_HZ / LOW_HZ))
            draw.text(
                (4, y - 6),
                f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
                FAINT,
                font,
            )
    for time in np.arange(np.ceil(begin), end, 1.0):
        x = LEFT + (time - begin) / (end - begin) * WIDTH
        draw.line((x, image.height - FOOT - 4, x, image.height - FOOT), INK)
        draw.text((x - 6, image.height - FOOT), f"{time:.0f}", FAINT, font)
    return image


def cut(root: Path, file: str, begin: float, end: float) -> np.ndarray:
    with sf.SoundFile(root / file) as sound:
        rate = sound.samplerate
        sound.seek(round(begin * rate))
        wave = sound.read(
            round((end - begin) * rate), dtype="float32", always_2d=True
        ).mean(1)
    shared = math.gcd(rate, RATE)
    return (
        resample_poly(wave, RATE // shared, rate // shared).astype(np.float32)
        if rate != RATE
        else wave
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pictures of steady stretches from near: under each "
            "picture the same with its usual level taken away at "
            "every pitch, so that whatever comes and goes stands "
            "out."
        )
    )
    parser.add_argument(
        "stretches", type=Path, help="a list of rows with id, file, from and to"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--sheets", type=int, default=1000)
    args = parser.parse_args()
    give_way()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = [
        (stretch, begin, end)
        for stretch in json.loads(args.stretches.read_text(encoding="utf-8"))
        for begin, end in rows_of(stretch)
    ]
    held = (None, None, None)
    for sheet in range(
        args.first, min(args.first + args.sheets, -(-len(wanted) // ROWS))
    ):
        strips = []
        for stretch, begin, end in wanted[sheet * ROWS : (sheet + 1) * ROWS]:
            if held[0] != stretch["id"]:
                wave = cut(args.root, stretch["file"], stretch["from"], stretch["to"])
                held = (
                    stretch["id"],
                    wave,
                    tuple(
                        np.median(
                            level_of(wave, 0, stretch["to"] - stretch["from"], height),
                            1,
                        )
                        for height in (RAW_HEIGHT, EVEN_HEIGHT)
                    ),
                )
            strips.append(
                strip(
                    held[1],
                    stretch["from"],
                    begin,
                    end,
                    held[2],
                    f"{stretch['id']}  {begin:.1f}-{end:.1f} s  {stretch.get('title', stretch['file'][-90:])}",  # noqa: E501
                )
            )
        page = Image.new(
            "RGB", (strips[0].width, sum(image.height for image in strips)), BACK
        )
        for index, image in enumerate(strips):
            page.paste(image, (0, index * image.height))
        page.save(args.out / f"{sheet:03d}.png")
        emit(
            sheet,
            ", ".join(
                dict.fromkeys(
                    row[0]["id"] for row in wanted[sheet * ROWS : (sheet + 1) * ROWS]
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
