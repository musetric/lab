from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from musetric_toolkit.stem_training.song_unet import RATE

TAPS, STOPS, PARTS = (32, 9.0, 1024)
EVERY = 20
STEPS = RATE / EVERY
MOST_CENTS = 200.0
PHRASE_S, NOTE_S = ((1.5, 6.0), (0.15, 1.2))
STANDS_STILL, FROM_THE_FIRST = (0.2, 0.5)
VIBRATO_HERTZ, VIBRATO_CENTS, WANDERS = ((4.0, 8.0), (15.0, 120.0), 0.1)
STARTS_S, GROWS_S = ((0.0, 0.5), (0.05, 0.5))
DRIFT_HERTZ, DRIFT_CENTS = ((0.3, 3.0), (3.0, 30.0))
SLIDES, FROM_BELOW, SLIDE_CENTS, SLIDE_S = (0.7, 0.8, (30.0, 200.0), (0.04, 0.25))


def in_ratio(draw: np.random.Generator, least: float, most: float) -> float:
    return least * (most / least) ** draw.random()


def wandering(
    at: np.ndarray,
    hertz: tuple[float, float],
    draw: np.random.Generator,
    waves: int = 6,
) -> np.ndarray:
    rates, begins = (draw.uniform(*hertz, waves), draw.uniform(0, 2 * np.pi, waves))
    return np.sin(2 * np.pi * at[:, None] * rates + begins).sum(1) / math.sqrt(
        waves / 2
    )


def phrase(at: np.ndarray, draw: np.random.Generator) -> np.ndarray:
    drifting = in_ratio(draw, *DRIFT_CENTS) * wandering(at, DRIFT_HERTZ, draw)
    wide, hertz, at_once = (
        0.0 if draw.random() < STANDS_STILL else in_ratio(draw, *VIBRATO_CENTS),
        draw.uniform(*VIBRATO_HERTZ),
        draw.random() < FROM_THE_FIRST,
    )
    turned = 2 * np.pi * np.cumsum(
        hertz * (1 + WANDERS * wandering(at, DRIFT_HERTZ, draw))
    ) / STEPS + draw.uniform(0, 2 * np.pi)
    grown, slid, slides = (
        np.empty(len(at)),
        np.zeros(len(at)),
        draw.uniform(0, SLIDES),
    )
    begin = 0
    while begin < len(at):
        end = begin + round(in_ratio(draw, *NOTE_S) * STEPS)
        since = at[begin:end] - at[begin]
        grown[begin:end] = draw.uniform(0.5, 1.0) * (
            1.0
            if at_once
            else np.clip(
                (since - draw.uniform(*STARTS_S)) / draw.uniform(*GROWS_S), 0, 1
            )
        )
        if draw.random() < slides:
            far = in_ratio(draw, *SLIDE_CENTS) * (
                -1 if draw.random() < FROM_BELOW else 1
            )
            slid[begin:end] = (
                far
                * (1 + np.cos(np.pi * np.clip(since / in_ratio(draw, *SLIDE_S), 0, 1)))
                / 2
            )
        begin = end
    return drifting + wide * grown * np.sin(turned) + slid


def movement(samples: int, draw: np.random.Generator) -> np.ndarray:
    count = math.ceil(samples / EVERY) + 1
    cents, begin = (np.empty(count), 0)
    while begin < count:
        long = round(draw.uniform(*PHRASE_S) * STEPS)
        cents[begin : begin + long] = phrase(np.arange(long) / STEPS, draw)[
            : count - begin
        ]
        begin += long
    size = round(0.02 * STEPS) | 1
    even = np.hanning(size + 2)[1:-1]
    return np.clip(
        np.convolve(np.pad(cents, size // 2, mode="edge"), even / even.sum(), "valid"),
        -MOST_CENTS,
        MOST_CENTS,
    )


def ahead_of(cents: np.ndarray) -> np.ndarray:
    faster = 2 ** (cents / 1200) - 1
    ahead = np.concatenate(([0.0], np.cumsum((faster[1:] + faster[:-1]) / 2))) * EVERY
    return ahead - ahead[-1] * np.arange(len(ahead)) / (len(ahead) - 1)


@lru_cache(maxsize=2)
def kernel(device: str) -> torch.Tensor:
    far = (
        torch.arange(1 - TAPS // 2, TAPS // 2 + 1, dtype=torch.float64)[:, None]
        - torch.arange(PARTS + 2, dtype=torch.float64) / PARTS
    )
    inside = torch.special.i0(
        STOPS * (1 - (2 * far / TAPS).square()).clamp(min=0).sqrt()
    ) * (far.abs() <= TAPS / 2)
    return (
        torch.sinc(far)
        * inside
        / torch.special.i0(torch.tensor(STOPS, dtype=torch.float64))
    ).to(device, torch.float32)


def read_ahead(wave: torch.Tensor, ahead: np.ndarray) -> torch.Tensor:
    length, held = (
        wave.shape[-1],
        torch.from_numpy(ahead).to(wave.device, torch.float32),
    )
    here = torch.arange(length, device=wave.device)
    step, part = (here // EVERY, (here % EVERY).to(torch.float32) / EVERY)
    off = torch.lerp(held[step], held[(step + 1).clamp(max=len(held) - 1)], part)
    whole = off.floor()
    part, first = ((off - whole) * PARTS, here + whole.long())
    near = part.long()
    part, out = (part - near, torch.zeros_like(wave))
    for tap, weights in zip(
        range(1 - TAPS // 2, TAPS // 2 + 1), kernel(str(wave.device)), strict=False
    ):
        at = first + tap
        out += wave[..., at.clamp(0, length - 1)] * (
            torch.lerp(weights[near], weights[near + 1], part)
            * ((at >= 0) & (at < length))
        )
    return out


def shaken(
    wave: torch.Tensor, draw: np.random.Generator
) -> tuple[torch.Tensor, np.ndarray]:
    cents = movement(wave.shape[-1], draw)
    return (read_ahead(wave, ahead_of(cents)), cents)
