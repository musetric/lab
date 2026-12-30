from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.stem_training.manifest import say

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

RATE, SIZE, HOP = (16000, 512, 128)
BANDS = 18
LOWEST_HZ, HIGHEST_HZ = (250, 7000)
STEP = 12
WITHIN_DB = 12
STEEPEST = 97
CHUNK = 20000
DRAWS = 4000


def load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def reverbs(tables: Iterable[dict]) -> dict[str, bool]:
    found: dict[str, bool] = {}
    for table in tables:
        for row in table["heard"]:
            if row["track"] == "dry_lead":
                found[row["song"]] = (
                    found.get(row["song"], False) or "reverb or echo" in row["heard"]
                )
    return found


def samples(ffmpeg: Path, path: Path) -> np.ndarray:
    done = subprocess.run(  # noqa: S603
        [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(done.stdout, np.float32)


def band_levels(voice: np.ndarray) -> np.ndarray:
    edges = np.geomspace(LOWEST_HZ, HIGHEST_HZ, BANDS + 1)
    band = np.digitize(np.fft.rfftfreq(SIZE, 1 / RATE), edges) - 1
    found = []
    for start in range(0, len(voice) - SIZE, HOP * CHUNK):
        frames = np.lib.stride_tricks.sliding_window_view(
            voice[start : start + HOP * CHUNK + SIZE - HOP], SIZE
        )[::HOP]
        power = np.abs(np.fft.rfft(frames * np.hanning(SIZE), axis=1)) ** 2
        found.append(
            np.stack([power[:, band == number].sum(1) for number in range(BANDS)], 1)
        )
    return 10 * np.log10(np.concatenate(found) + 1e-09)


def steepest_fall(voice: np.ndarray) -> float:
    levels = band_levels(voice)
    loud = np.percentile(levels, 95, 0) - WITHIN_DB
    falls = []
    for number in range(BANDS):
        level = levels[:, number]
        begins = np.flatnonzero(level[:-STEP] > loud[number])
        falls.append(np.percentile(level[begins] - level[begins + STEP], STEEPEST))
    return float(np.median(falls))


def told_apart(dry: list[float], wet: list[float]) -> float:
    more = np.array(dry)[:, None] - np.array(wet)
    return float(((more > 0).mean() + (more >= 0).mean()) / 2)


def by_chance(dry: list[float], wet: list[float]) -> float:
    draw, whole, reached = (
        np.random.default_rng(1),
        np.array([*wet, *dry]),
        told_apart(dry, wet),
    )
    shuffled = (draw.permutation(whole) for _ in range(DRAWS))
    return float(
        np.mean(
            [
                told_apart(one[len(wet) :], one[: len(wet)]) >= reached
                for one in shuffled
            ]
        )
    )


def tell(name: str, dry: list[float], wet: list[float]) -> None:
    say(
        f"{name}: {told_apart(dry, wet):.2f} of the pairs in the right "
        f"order, by chance {by_chance(dry, wet):.3f}; {len(wet)} wet, {len(dry)} without"  # noqa: E501
    )
