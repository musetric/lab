from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

CLASSES, A4 = (12, 440.0)
WINDOW, HOP = (16384, 8192)
LOW, HIGH = (130.0, 2100.0)
QUIET = 0.01
AROUND, STANDS_OUT = (41, 4.0)
TURNS = (-2, -1, 0, 1, 2)


def pitch_classes(wave: torch.Tensor, rate: int) -> torch.Tensor:
    hertz = torch.fft.rfftfreq(WINDOW, 1 / rate, device=wave.device)
    use = (hertz > LOW) & (hertz < HIGH)
    note = (torch.log2(hertz[use] / A4) * CLASSES).round().long() % CLASSES
    level = torch.stft(
        wave.mean(0),
        WINDOW,
        HOP,
        window=torch.hann_window(WINDOW, device=wave.device),
        return_complex=True,
    ).abs()
    beside = functional.avg_pool1d(level.T[:, None], AROUND, 1, AROUND // 2)[:, 0].T
    level = level * (
        (level >= level.roll(1, 0))
        & (level >= level.roll(-1, 0))
        & (level > STANDS_OUT * beside)
    )
    level = level[use]
    top = level.amax(0)
    heard = top > QUIET * top.max()
    held = torch.zeros(CLASSES, device=wave.device).index_add_(
        0, note, (level[:, heard] / top[heard].clamp(min=1e-09)).sqrt().sum(1)
    )
    held = held - held.mean()
    return held / held.norm().clamp(min=1e-09)


def fits(own: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    return torch.stack([others.roll(turn, 1) @ own for turn in TURNS], 1)


def best_of(
    own: torch.Tensor, others: torch.Tensor, allowed: list[int], most: int
) -> list[tuple[int, int, float]]:
    best, turn = fits(own, others[allowed]).max(1)
    order = np.argsort(-best.cpu().numpy(), kind="stable")[:most]
    return [
        (allowed[int(at)], TURNS[int(turn[int(at)])], round(float(best[int(at)]), 3))
        for at in order
    ]
