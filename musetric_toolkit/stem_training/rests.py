from __future__ import annotations

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import RATE

KNOTS = 50


def share(places: list[list[float]], length: int, device: torch.device) -> torch.Tensor:
    step = RATE // KNOTS
    knots = torch.zeros(-(-length // step) + 1, device=device)
    for start, end in places:
        knots[round(start * KNOTS) : round(end * KNOTS) + 1] = 1
    return functional.interpolate(
        knots[None, None],
        size=(len(knots) - 1) * step + 1,
        mode="linear",
        align_corners=True,
    )[0, 0, :length]


def parted(
    wave: torch.Tensor, away: dict[str, tuple[list[list[float]], torch.Tensor | None]]
) -> torch.Tensor:
    shown = [share(places, wave.shape[1], wave.device) for places, _ in away.values()]
    left = 1 - sum(shown, torch.zeros(wave.shape[1], device=wave.device))
    gone = [
        wave * gate if sound is None else wave * gate + sound * left
        for gate, (_, sound) in zip(shown, away.values(), strict=False)
    ]
    return torch.stack([wave - sum(gone, torch.zeros_like(wave)), *gone])
