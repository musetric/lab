from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    import numpy as np

SOUNDS, GAPS_SECONDS, SOFTER_DB = (6, (1.5, 12.0), 8.0)
EVENED_DB = 6.0
MOMENT = RATE // 20


def thrown(
    sounds: list[torch.Tensor],
    length: int,
    draw: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    sounds = [
        functional.pad(sound, (0, max(0, MOMENT - sound.shape[1]))) for sound in sounds
    ]
    sounds = [
        sound
        / functional.avg_pool1d(
            sound.square().mean(0)[None], MOMENT, MOMENT // 4, ceil_mode=True
        )
        .max()
        .sqrt()
        .clamp(min=1e-09)
        for sound in sounds
    ]
    gap = math.exp(draw.uniform(*map(math.log, GAPS_SECONDS)))
    wave, at = (torch.zeros(2, length, device=device), draw.exponential(gap))
    while (start := int(at * RATE)) < length:
        sound = sounds[int(draw.integers(len(sounds)))][:, : length - start]
        wave[:, start : start + sound.shape[1]] += sound * 10 ** (
            -draw.uniform(0, SOFTER_DB) / 20
        )
        at += draw.exponential(gap)
    return wave


def met(
    first: torch.Tensor, second: torch.Tensor, edge: int
) -> tuple[int, torch.Tensor]:
    reach = min(MOMENT, (first.shape[1] - edge) // 2)
    begins = first.shape[1] - edge - reach
    tail, head = (first[:, begins:], second[:, :edge])
    power = (
        functional.avg_pool1d(tail.square().sum(0)[None], edge, 1)[0]
        * edge
        * head.square().sum()
    )
    alike = functional.conv1d(tail[None], head[None])[0, 0] / power.sqrt().clamp(
        min=1e-09
    )
    cut = int(alike.argmax())
    turn = torch.linspace(0, math.pi / 2, edge, device=first.device)
    over = tail[:, cut : cut + edge] * turn.cos() + head * turn.sin()
    return (begins + cut, over / (1 + alike[cut].clamp(0, 1) * (2 * turn).sin()).sqrt())


def repeated(
    wave: torch.Tensor, length: int, draw: np.random.Generator
) -> torch.Tensor:
    edge = min(MOMENT, wave.shape[1] // 4)
    size, over = met(wave, wave, edge)
    ring = torch.cat((over, wave[:, edge:size]), 1)
    begin = int(draw.integers(size))
    laid = ring.repeat(1, -(-(begin + length) // size))[:, begin : begin + length]
    return laid / laid.square().mean().sqrt().clamp(min=1e-09)


def end_to_end(pieces: list[torch.Tensor]) -> torch.Tensor:
    levels = torch.stack(
        [piece.square().mean().sqrt().clamp(min=1e-09) for piece in pieces]
    )
    most = 10 ** (EVENED_DB / 20)
    pieces = [
        piece * gain
        for piece, gain in zip(
            pieces, (levels.median() / levels).clamp(1 / most, most), strict=False
        )
    ]
    edge = min(MOMENT, min(piece.shape[1] for piece in pieces) // 4)
    laid = pieces[0]
    for piece in pieces[1:]:
        size, over = met(laid, piece, edge)
        laid = torch.cat((laid[:, :size], over, piece[:, edge:]), 1)
    return laid
