# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from musetric_toolkit.stem_sources.eyes import near
from musetric_toolkit.stem_sources.listening import picture

HEIGHT, TITLE, GAP, FOOT = (270, 28, 8, 26)
REACH_DB = 70
LOST_FROM_DB, LOST_WHOLE_DB = (6, 12)
VOICE_REACH_DB = 45
VOICE_FROM_HZ = 150
SPREAD = (5, 5)
QUIET_SHARE, OVER_FLOOR_DB, SOUNDS_DB = (10, 9, -130)
BLUE = ((18, 22, 27), (16, 70, 150), (30, 130, 255), (150, 215, 255))


def painted(place: np.ndarray, colours: tuple) -> np.ndarray:
    at = np.clip(place, 0, 1) * (len(colours) - 1)
    return np.stack(
        [
            np.interp(at, range(len(colours)), [colour[channel] for colour in colours])
            for channel in range(3)
        ],
        -1,
    )


def smooth(level: np.ndarray) -> np.ndarray:
    power = 10 ** (level / 10)
    for axis, size in enumerate(SPREAD):
        padded = np.pad(
            power,
            [(size // 2, size // 2) if axis == other else (0, 0) for other in range(2)],
            mode="edge",
        )
        power = np.lib.stride_tricks.sliding_window_view(padded, size, axis=axis).mean(
            -1
        )
    return 10 * np.log10(power + 1e-20)


def floor_of(wave: np.ndarray) -> np.ndarray:
    level = near.level_of(wave, 0, len(wave) / near.RATE, HEIGHT)
    sounding = level[:, level.max(0) > SOUNDS_DB]
    if not sounding.shape[1]:
        return np.full((HEIGHT, 1), -np.inf)
    return np.percentile(sounding, QUIET_SHARE, axis=1)[:, None]


def share_lost(
    true: np.ndarray, found: np.ndarray, top: float, floor: np.ndarray
) -> np.ndarray:
    pitch = np.geomspace(near.HIGH_HZ, near.LOW_HZ, len(true))[:, None]
    voice = (smooth(true) > np.maximum(top - VOICE_REACH_DB, floor + OVER_FLOOR_DB)) & (
        pitch >= VOICE_FROM_HZ
    )
    return (
        np.clip(
            (smooth(true) - smooth(found) - LOST_FROM_DB)
            / (LOST_WHOLE_DB - LOST_FROM_DB),
            0,
            1,
        )
        * voice
    )


def top_of(level: np.ndarray) -> float:
    return float(max(np.percentile(level, 99.5), level.max() - near.BRIGHTEST_DB))


def row(
    level: np.ndarray, top: float, lost: tuple[np.ndarray, np.ndarray] | None = None
) -> Image.Image:
    colours = painted((level - top + REACH_DB) / REACH_DB, picture.HEAT)
    if lost:
        share, true = lost
        colours += (
            painted((true - top + VOICE_REACH_DB) / VOICE_REACH_DB * 0.75 + 0.25, BLUE)
            - colours
        ) * share[..., None]
    return Image.fromarray(colours.astype("uint8"))


def font_of(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("arial.ttf", size)


def sheet(
    true: Path,
    band: Path | None,
    found: list[tuple[str, Path]],
    start: float,
    end: float,
    titles: tuple[str, str],
) -> Image.Image:
    wave = near.read(true)
    voice, floor = (near.level_of(wave, start, end, HEIGHT), floor_of(wave))
    top = top_of(voice)
    rows = [(titles[0], row(voice, top))]
    if band:
        music = near.level_of(near.read(band), start, end, HEIGHT)
        rows.append((titles[1], row(music, top_of(music))))
    for title, path in found:
        level = near.level_of(near.read(path), start, end, HEIGHT)
        rows.append(
            (title, row(level, top, (share_lost(voice, level, top, floor), voice)))
        )
    out = Image.new(
        "RGB",
        (near.LEFT + near.WIDTH + 8, len(rows) * (TITLE + HEIGHT + GAP) + FOOT),
        near.BACK,
    )
    draw = ImageDraw.Draw(out)
    for index, (title, image) in enumerate(rows):
        y = index * (TITLE + HEIGHT + GAP)
        draw.text((near.LEFT, y + 4), title, near.INK, font_of(18))
        out.paste(image, (near.LEFT, y + TITLE))
        for pitch in near.MARKS_HZ:
            at = (
                y
                + TITLE
                + HEIGHT
                * (1 - np.log(pitch / near.LOW_HZ) / np.log(near.HIGH_HZ / near.LOW_HZ))
            )
            draw.text(
                (4, at - 8),
                f"{pitch // 1000}k" if pitch >= 1000 else str(pitch),
                near.FAINT,
                font_of(13),
            )
    step = next(step for step in near.STEPS_SECONDS if (end - start) / step <= 12)
    for time in np.arange(np.ceil(start / step - 1e-06) * step, end, step):
        x = near.LEFT + (time - start) / (end - start) * near.WIDTH
        draw.line((x, out.height - FOOT - GAP, x, out.height - FOOT - 2), near.FAINT)
        draw.text(
            (x - 16, out.height - FOOT + 2),
            near.clock(time, step),
            near.FAINT,
            font_of(14),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Draw what networks took out of a mix, and in blue the "
            "parts of the true voice that they lost."
        )
    )
    parser.add_argument("true", type=Path)
    parser.add_argument("found", nargs="+", help="title=file")
    parser.add_argument("--band", type=Path)
    parser.add_argument("--from", dest="start", type=float, required=True)
    parser.add_argument("--to", dest="end", type=float, required=True)
    parser.add_argument("--titles", nargs=2, default=("the true voice", "the band"))
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    found = [
        (title, Path(path))
        for title, _, path in (text.partition("=") for text in arguments.found)
    ]
    sheet(
        arguments.true,
        arguments.band,
        found,
        arguments.start,
        arguments.end,
        tuple(arguments.titles),
    ).save(arguments.out)


if __name__ == "__main__":
    main()
