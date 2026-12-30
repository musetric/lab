from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    from collections.abc import Sequence

FFT, HOP, PIECE = (8192, 1024, 512)
LOW, HIGH = (200.0, 3000.0)
DOWN_DB, QUIET_DB, LOUD_PART = (-40.0, -20.0, 0.95)
AROUND, STANDS_OUT = (41, 4.0)


def powers(wave: torch.Tensor) -> torch.Tensor:
    first, last = (round(edge * FFT / RATE) for edge in (LOW, HIGH))
    window, whole = (
        torch.hann_window(FFT, device=wave.device),
        functional.pad(wave.float(), (FFT // 2, FFT // 2)),
    )
    frames = wave.shape[-1] // HOP + 1
    pieces = [
        whole[:, start * HOP : (min(start + PIECE, frames) - 1) * HOP + FFT]
        for start in range(0, frames, PIECE)
    ]
    return torch.cat(
        [
            torch.stft(
                piece, FFT, HOP, window=window, center=False, return_complex=True
            )[:, first - 1 : last + 2]
            .abs()
            .square()
            .sum(0)
            for piece in pieces
        ],
        1,
    )


def loudness(power: torch.Tensor) -> torch.Tensor:
    return functional.avg_pool1d(power.T[:, None], 3, 1)[:, 0].T * 3


def held_tones(
    power: torch.Tensor, top: torch.Tensor, least: float = 1.0
) -> torch.Tensor:
    peak = power[1:-1] == functional.max_pool1d(power.T[:, None], 3, 1)[:, 0].T
    beside = functional.avg_pool1d(
        power.sqrt().T[:, None], AROUND, 1, AROUND // 2, count_include_pad=False
    )[:, 0].T
    tone = (
        peak
        & (loudness(power) > top * 10 ** (DOWN_DB / 10))
        & (power.sqrt() > STANDS_OUT * beside)[1:-1]
    )
    near = functional.max_pool1d(tone.float().T[:, None], 3, 1, 1)[:, 0].T
    size = 2 * round(least * RATE / HOP / 2) + 1
    core = -functional.max_pool1d(
        -functional.pad(near, (size // 2, size // 2))[:, None], size, 1
    )[:, 0]
    return tone & (functional.max_pool1d(core[:, None], size, 1, size // 2)[:, 0] > 0)


def held_moments(
    voices: Sequence[torch.Tensor], moment: int, least: float = 1.0
) -> tuple[list[int], list[int]]:
    length = max(voice.shape[-1] for voice in voices)
    top = torch.quantile(
        loudness(
            powers(
                sum(
                    functional.pad(voice, (0, length - voice.shape[-1]))
                    for voice in voices
                )
            )
        ).amax(0),
        LOUD_PART,
    )
    loudest = torch.zeros(max(length // moment, 1), device=top.device)
    for power in map(powers, voices):
        level = (loudness(power) * held_tones(power, top, least)).amax(0) / top.clamp(
            min=1e-20
        )
        at = (torch.arange(len(level), device=top.device) * HOP // moment).clamp(
            max=len(loudest) - 1
        )
        loudest.scatter_reduce_(0, at, level, "amax")
    loud = loudest >= 10 ** (QUIET_DB / 10)
    return tuple(
        torch.nonzero(kind).flatten().tolist() for kind in ((loudest > 0) & ~loud, loud)
    )
