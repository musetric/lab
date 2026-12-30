from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.bank import CAPSULES, DIRECT_SECONDS, LISTED
from musetric_toolkit.stem_sources.clean.noise_laid import ASSETS
from musetric_toolkit.stem_sources.clean.sounds import read
from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    from pathlib import Path

BLOCK, EVENED = (RATE // 100, 5)
LEAST_RANGE_DB, OVER_THE_FLOOR_DB, FADE_BLOCKS = (50.0, 6.0, 10)


def range_and_end(heard: torch.Tensor) -> tuple[float, int]:
    power = heard.square().sum(0)
    blocks = (
        power[: len(power) // BLOCK * BLOCK].view(-1, BLOCK).mean(1).double().numpy()
        + 1e-20
    )
    floor = float(np.median(blocks[-max(3, len(blocks) // 6) :]))
    even = np.convolve(blocks, np.ones(EVENED) / EVENED, "same")
    over = np.flatnonzero(even > floor * 10 ** (OVER_THE_FLOOR_DB / 10))
    return (
        10 * math.log10(blocks[0] / floor),
        (int(over[-1]) + 1 if len(over) else 1) * BLOCK,
    )


def without_its_floor(wave: torch.Tensor) -> torch.Tensor | None:
    heard = wave[:, max(0, int(wave.abs().sum(0).argmax()) - BLOCK // 4) :]
    stands_over, end = range_and_end(heard)
    if stands_over < LEAST_RANGE_DB:
        return None
    first = int(heard[:, :BLOCK].abs().sum(0).argmax())
    echo = heard[:, first : max(end, first + 2 * BLOCK)].clone()
    gone, rise = (int(seconds * RATE) for seconds in DIRECT_SECONDS)
    echo[:, :gone] = 0
    echo[:, gone : gone + rise] *= torch.linspace(0, 1, rise)
    fade = min(FADE_BLOCKS * BLOCK, echo.shape[1] // 2)
    echo[:, -fade:] *= torch.cos(torch.linspace(0, math.pi / 2, fade)).square()
    return echo


def recorded_rooms(half: str, listed_in: Path = LISTED) -> list[torch.Tensor]:
    rows = [
        row
        for row in json.loads(listed_in.read_text(encoding="utf-8"))["recorded rooms"]
        if row["half"] == half
    ]
    found = []
    for row in rows:
        wave = read(ASSETS / row["file"])
        if (
            echo := without_its_floor(wave[list(CAPSULES.get(len(wave), (0,)))])
        ) is not None:
            found.append(echo.expand(2, -1) / echo.square().sum(1).mean().sqrt())
    return found
