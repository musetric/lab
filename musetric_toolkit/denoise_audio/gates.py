# ruff: noqa: PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio.tensors import (
    along,
    array,
    boxed,
    energy,
    frames_at,
    interp,
    median,
    on_card,
    quantile,
)

HOP, SIZE = 256, 1024
EDGES_HZ = 140 * 2 ** (np.arange(8) * 0.76)
EVEN_FRAMES, STEADY_S, WITHIN_S = 9, 0.3, 0.06
FALLS_DB, FALLS_IN, SPREAD_BEFORE_DB, SPREAD_AFTER_DB, SAME_SHAPE_DB = (
    6.0,
    0.7,
    2.2,
    2.6,
    4.0,
)
FRAMES_AT_ONCE = 8192
UNDER_LOUD_DB, SILENT_DB, LONGER_WITHIN_DB, LONGEST_S = 15.0, -125.0, 3.5, 3.0
SHUT_DB, SHUT_FRAMES = 6.0, 7
AGREE_DB, ALONE_FALLS_DB = 3.0, 12.0


@dataclass(frozen=True)
class Gate:
    opened_s: float
    shuts_s: float
    falls_db: float


def db(power: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(power.clamp(min=1e-20))


def by_bands(rows: torch.Tensor, hertz: np.ndarray) -> torch.Tensor:
    edges = np.searchsorted(hertz, EDGES_HZ)
    return torch.stack(
        [rows[:, first:last].sum(1) for first, last in itertools.pairwise(edges)], 1
    )


@on_card
def levels(audio: torch.Tensor, rate: int) -> torch.Tensor:
    hertz, shape, count = (
        np.arange(SIZE // 2 + 1) * rate / SIZE,
        np.hanning(SIZE + 1)[:-1],
        len(audio) // HOP + 1,
    )
    window, rows = torch.as_tensor(shape, device=audio.device), []
    for first in range(0, count, FRAMES_AT_ONCE):
        frames = frames_at(
            audio.to(torch.float64),
            first,
            min(first + FRAMES_AT_ONCE, count),
            SIZE,
            HOP,
        )
        rows.append(
            by_bands(
                energy(torch.fft.rfft(frames * window, dim=2))
                / (SIZE * np.square(shape).sum()),
                hertz,
            )
        )
    return torch.cat(rows)


def believed(found: list[Gate], opened: list[np.ndarray]) -> list[Gate]:
    if len(found) < 2:
        return [gate for gate in found if gate.falls_db >= ALONE_FALLS_DB]
    apart = np.sqrt(
        np.square(np.stack(opened)[:, None] - np.stack(opened)[None]).mean(2)
    )
    alike = (apart < AGREE_DB).sum(1)
    like = apart[alike.argmax()] < AGREE_DB
    return (
        [gate for gate, one in zip(found, like, strict=False) if one]
        if like.sum() >= max(2, len(found) / 2)
        else []
    )


@on_card
def falls_of(audio: torch.Tensor, rate: int) -> tuple[list[Gate], list[np.ndarray]]:
    level = db(boxed(levels(audio, rate), EVEN_FRAMES, 0))
    step = rate / HOP
    wide, gap, total = (
        round(STEADY_S * step),
        round(WITHIN_S * step),
        db((10 ** (level / 10)).sum(1)),
    )
    if len(level) < 2 * wide + gap + 2 or not (total > SILENT_DB).any():
        return [], []
    near = level.unfold(0, wide, 1)
    middle, spread = median(near, 2), near.std(2, correction=0).mean(1)
    first = len(near) - wide - gap
    before, after = middle[:first], middle[wide + gap :]
    falls = before - after
    loud = quantile(total[total > SILENT_DB], 0.95)
    good = (
        (spread[:first] < SPREAD_BEFORE_DB)
        & (spread[wide + gap :] < SPREAD_AFTER_DB)
        & ((falls > FALLS_DB).to(torch.float64).mean(1) >= FALLS_IN)
    )
    good &= (
        (falls.std(1, correction=0) < SAME_SHAPE_DB)
        & (db((10 ** (before / 10)).sum(1)) < loud - UNDER_LOUD_DB)
        & (db((10 ** (after / 10)).sum(1)) > SILENT_DB)
    )
    level, before, falls, good = array((level, before, falls, good))
    found, opened = [], []
    for start, end in nf.runs_of(good):
        at = start + int(falls[start:end].mean(1).argmax())
        begins, stays = at, before[at]
        while (
            begins > 0
            and at - begins < LONGEST_S * step
            and np.abs(level[begins - 1] - stays).mean() < LONGER_WITHIN_DB
        ):
            begins -= 1
        found.append(
            Gate(
                round(begins / step, 3),
                round((at + wide) / step, 3),
                round(float(falls[at].mean()), 1),
            )
        )
        opened.append(before[at])
    return found, opened


def gates_of(audio: np.ndarray, rate: int) -> list[Gate]:
    return believed(*falls_of(audio, rate))


@on_card
def open_floor(power: torch.Tensor, gate: Gate, rate: int) -> torch.Tensor:
    first, last = int(np.ceil((gate.opened_s * rate + nf.SIZE / 2) / nf.HOP)), int(
        (gate.shuts_s * rate - nf.SIZE / 2) / nf.HOP
    )
    return power[first : max(last, first + 1)].mean(0)


@on_card
def shut_at(audio: torch.Tensor, floor: torch.Tensor, rate: int) -> torch.Tensor:
    level = db(boxed(levels(audio, rate), SHUT_FRAMES, 0))
    usual = db(
        by_bands(floor[None], np.arange(nf.BINS) * rate / nf.SIZE) * audio.shape[1] / 2
    )
    under = median(level - usual, 1) < -SHUT_DB
    return interp(
        along(len(audio)),
        along(len(level), HOP),
        boxed(under[:, None].to(torch.float32), 3, 0)[:, 0],
    )
