# ruff: noqa: PLR2004
from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional

from musetric_toolkit.stem_training.examples import TAIL, unit_energy
from musetric_toolkit.stem_training.manifest import CATALOG, checked_file
from musetric_toolkit.stem_training.separate import DATA
from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    from pathlib import Path

LENGTH, RIDGE = (2**17, 0.001)
BLOCK = RATE // 20
NOISE_S, FIRST_S, LATEST_S, STANDS_OVER = ((1.2, 1.4), 0.1, 1.2, 2)
LEAST_DB = 20


def hit(name: str) -> torch.Tensor:
    audio, rate = sf.read(
        checked_file(DATA, {"file": name}), dtype="float64", always_2d=True
    )
    if rate != RATE:
        raise ValueError(f"a hit at {rate} Hz")
    return torch.from_numpy(audio.T)


def hits() -> list[tuple[torch.Tensor, torch.Tensor]]:
    rows = json.loads((CATALOG / "room_hits.json").read_text(encoding="utf-8"))
    if len(rows) < 2:
        raise ValueError("Need at least two room measurements")
    return [
        (hit(row["close"]).mean(0), hit(row["with_room"]) - hit(row["without_room"]))
        for row in rows
    ]


def fitted(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    given, heard = (
        [torch.fft.rfft(wave, LENGTH) for wave in side]
        for side in zip(*pairs, strict=False)
    )
    square = sum(wave.abs().square() for wave in given)
    return torch.fft.irfft(
        sum((one.conj() * other for one, other in zip(given, heard, strict=False)))
        / (square + RIDGE * square.mean()),
        LENGTH,
    )


def foretold(response: torch.Tensor, close: torch.Tensor, far: torch.Tensor) -> float:
    heard = torch.fft.rfft(far, LENGTH)
    return float(
        1
        - (heard - torch.fft.rfft(close, LENGTH) * torch.fft.rfft(response))
        .abs()
        .square()
        .sum()
        / heard.abs().square().sum()
    )


def tail_of(response: torch.Tensor) -> tuple[torch.Tensor, dict]:
    def loud(begin, end):
        return (
            response[:, torch.arange(int(begin * RATE), int(end * RATE))]
            .square()
            .mean(0)
        )

    noise = float(loud(*NOISE_S).unfold(0, BLOCK, BLOCK).mean(1).median())
    direct = int(loud(0, FIRST_S).argmax())
    blocks = loud(0, LATEST_S)[direct:].unfold(0, BLOCK, BLOCK).mean(1)
    gone = torch.nonzero(blocks < STANDS_OVER * noise).flatten()
    end = direct + BLOCK * (int(gone[0]) if len(gone) else len(blocks))
    echo = response[:, : max(end, BLOCK)].clone()
    echo[:, -BLOCK:] *= torch.linspace(1, 0, BLOCK, dtype=torch.float64)

    def decibels(power):
        return round(10 * math.log10(max(power, 1e-20) / max(noise, 1e-20)), 1)

    return (
        unit_energy(functional.pad(echo, (0, TAIL - echo.shape[1])).float()),
        {
            "direct_ms": round(1000 * direct / RATE, 1),
            "tail_over_noise_db": decibels(float(blocks[1])),
            "seconds": round(end / RATE, 2),
            "blocks_db": [decibels(float(block)) for block in blocks],
        },
    )


def recorded_room(kept: Path) -> tuple[torch.Tensor, dict]:
    if kept.exists():
        held = np.load(kept, allow_pickle=False)
        return (
            torch.from_numpy(held["echo"]),
            {
                "tail_over_noise_db": float(held["over"]),
                "seconds": float(held["seconds"]),
            },
        )
    pairs = hits()
    echo, told = tail_of(fitted(pairs))
    told["one_hit_from_the_others"] = [
        round(foretold(fitted(pairs[:at] + pairs[at + 1 :]), *pairs[at]), 2)
        for at in range(len(pairs))
    ]
    np.savez(
        kept,
        echo=echo.numpy(),
        over=told["tail_over_noise_db"],
        seconds=told["seconds"],
    )
    return (echo, told)
