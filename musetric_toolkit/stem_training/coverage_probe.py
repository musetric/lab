from __future__ import annotations

import torch

from musetric_toolkit.stem_training.song_unet import RATE

HALF = RATE // 2
LEVEL, SOLO_GAIN = (0.08, 1.4)
SOUNDING, LOUD_PART, HEARD = (0.001, 0.01, 0.1)


def power(wave: torch.Tensor, span: int = HALF) -> torch.Tensor:
    return wave.square().mean(0).unfold(0, span, span).mean(1)


def densest_at(wave: torch.Tensor, seconds: int) -> int:
    if wave.shape[1] <= seconds * RATE:
        return 0
    loud = power(wave, RATE)
    return (
        int(
            (loud > SOUNDING * loud.max()).float().unfold(0, seconds, 1).sum(1).argmax()
        )
        * RATE
    )


def densest(wave: torch.Tensor, seconds: int) -> torch.Tensor:
    start = densest_at(wave, seconds)
    return wave[:, start : start + seconds * RATE]


def leveled(wave: torch.Tensor) -> torch.Tensor:
    loud = power(wave)
    return wave * LEVEL / (loud[loud > SOUNDING * loud.max()].mean().sqrt() + 1e-09)


def looped(wave: torch.Tensor, length: int) -> torch.Tensor:
    return wave.repeat(1, -(-length // wave.shape[1]))[:, :length]


def shares(found: torch.Tensor, *true: torch.Tensor) -> list[float]:
    parts = torch.stack([wave.flatten() for wave in true]).double()
    return torch.linalg.lstsq(
        parts @ parts.T, parts @ found.flatten().double()
    ).solution.tolist()
