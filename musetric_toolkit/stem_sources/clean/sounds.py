# ruff: noqa: PLR2004
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import soundfile as sf
import torch
import torchaudio

from musetric_toolkit.stem_training.song_unet import RATE

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

BLOCK, STANDS_OVER, LEAST = (RATE // 50, 4.0, 0.001)


def read(path: Path) -> torch.Tensor:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.T.copy())
    return wave if rate == RATE else torchaudio.functional.resample(wave, rate, RATE)


def without_depth(wave: torch.Tensor, lowest: float) -> torch.Tensor:
    size = wave.shape[1] + RATE
    hertz = torch.fft.rfftfreq(size, 1 / RATE, device=wave.device)
    return torch.fft.irfft(
        torch.fft.rfft(wave, n=size)
        / (1 + (lowest / hertz.clamp(min=0.001)) ** 8).sqrt(),
        n=size,
    )[:, : wave.shape[1]]


def through(wave: torch.Tensor, echo: torch.Tensor) -> torch.Tensor:
    size = 2 ** math.ceil(math.log2(wave.shape[1] + echo.shape[1]))
    return torch.fft.irfft(
        torch.fft.rfft(wave, n=size) * torch.fft.rfft(echo, n=size), n=size
    )[:, : wave.shape[1]]


def cut_tail(echo: torch.Tensor) -> tuple[torch.Tensor, float]:
    blocks = echo.square().sum(0).unfold(0, BLOCK, BLOCK).mean(1)
    floor = blocks[-len(blocks) // 6 :].median()
    loud = torch.nonzero(
        blocks > torch.maximum(STANDS_OVER * floor, LEAST**2 * blocks.max())
    ).flatten()
    end = min(echo.shape[1], (int(loud[-1]) + 2) * BLOCK)
    kept = echo[:, :end].clone()
    kept[:, -BLOCK:] *= torch.linspace(
        1, 0, BLOCK, dtype=kept.dtype, device=kept.device
    )
    return (kept, end / RATE)


def echo_between(dry: torch.Tensor, wet: torch.Tensor, seconds: float) -> torch.Tensor:
    size = 2 ** math.ceil(math.log2(dry.shape[-1] + seconds * RATE))
    given, heard = (
        torch.fft.rfft(dry.double(), n=size),
        torch.fft.rfft(wet.double(), n=size),
    )
    power = given.abs().square()
    return torch.fft.irfft(
        heard * given.conj() / (power + 0.001 * power.mean()), n=size
    )[:, : int(seconds * RATE)]


def foretold(echo: torch.Tensor, dry: torch.Tensor, wet: torch.Tensor) -> float:
    return float(
        1
        - (through(dry[None].double(), echo.double()) - wet).square().sum()
        / wet.square().sum()
    )


def end_to_end(
    pieces: list[torch.Tensor], length: int, draw: np.random.Generator
) -> torch.Tensor:
    parts, order, covered, last = ([], [], 0, -1)
    while covered < length:
        if not order:
            order = [int(at) for at in draw.permutation(len(pieces))]
            if len(order) > 1 and order[0] == last:
                order.append(order.pop(0))
        last = order.pop(0)
        whole = pieces[last].shape[1]
        size = max(min(whole, RATE // 5), int(whole * draw.uniform(0.6, 1.0)))
        start = int(draw.integers(whole - size + 1))
        part = pieces[last][:, start : start + size].clone()
        part = part.flip(1) if draw.random() < 0.5 else part
        part = -part if draw.random() < 0.5 else part
        fade = min(size // 3, parts[-1][1].shape[1] // 3, RATE // 4) if parts else 0
        if fade:
            rise = torch.linspace(0, math.pi / 2, fade, device=part.device).sin()
            part[:, :fade] *= rise
            parts[-1][1][:, -fade:] *= rise.flip(0)
        parts.append((covered - fade, part))
        covered += size - fade
    out = torch.zeros(pieces[0].shape[0], covered, device=pieces[0].device)
    for at, part in parts:
        out[:, at : at + part.shape[1]] += part
    return out[:, :length]


def looped(piece: torch.Tensor, length: int, draw: np.random.Generator) -> torch.Tensor:
    size = piece.shape[1]
    fade = min(size // 4, RATE // 4)
    rise = torch.linspace(0, math.pi / 2, fade, device=piece.device).sin()
    shape = torch.ones(size, device=piece.device)
    shape[:fade], shape[-fade:] = (rise, rise.flip(0))
    out, at = (torch.zeros(piece.shape[0], length + 2 * size, device=piece.device), 0)
    turn = int(draw.integers(size))
    while at < length + size:
        out[:, at : at + size] += piece * shape
        at += size - fade
    return out[:, turn % (size - fade) + fade :][:, :length]
