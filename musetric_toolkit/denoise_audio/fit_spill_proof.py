# ruff: noqa: PLR2004
from dataclasses import dataclass

import numpy as np
import torch

from musetric_toolkit.denoise_audio import spill_path as path
from musetric_toolkit.denoise_audio.fit_spill_filter import (
    fit_filter,
    observations,
    phase,
    walk,
)

CONTROL_S = (-43, -29, -17, 7, 13, 23, 37)
STRETCH_S = 4


@dataclass
class Half:
    heard: torch.Tensor
    played: torch.Tensor
    weights: torch.Tensor
    response: torch.Tensor
    index: torch.Tensor
    count: int


def half_fit(heard: torch.Tensor, played: torch.Tensor, live: torch.Tensor) -> Half:
    index = live.nonzero()[:, 0]
    span = slice(int(index[0]), int(index[-1]) + 1)
    heard, played, live = heard[:, span], played[:, :, span], live[span]
    fit = fit_filter(heard, played, live)
    weights = path.weights(heard - fit.spill, live)
    length = torch.cumsum(live.float(), 0) * path.HOP / path.RATE
    count = max(2, int(float(length[-1]) // STRETCH_S))
    segment = (length / float(length[-1]) * count).long().clamp(max=count - 1)
    return Half(heard, played, weights, fit.response, segment, count)


def trial(half: Half, sent: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    cross = half.weights * half.heard * sent.conj()
    times = (path.summed(cross)[:, None] * path.TURN.to(torch.complex128)).real
    score = torch.zeros(path.OCTAVES, len(path.LAGS), dtype=torch.float64)
    score.index_add_(0, path.OF_OCTAVE, times)
    frames = sent.shape[1]
    parts = observations(cross)
    crossing = path.OF_OCTAVE[path.OF] != path.OCTAVE
    edge = torch.unique(path.OF[crossing])
    mixed = torch.isin(path.OF, edge)
    groups = torch.searchsorted(edge, path.OF[mixed])
    bins = path.OCTAVE[mixed]
    boundary = cross[mixed]
    matched = torch.zeros(2, path.OCTAVES, half.count, dtype=torch.float64)
    power = torch.zeros_like(matched)
    for o in range(path.OCTAVES):
        rows = o == path.OCTAVE
        fixed = path.LAGS[(score.sum(0) - score[o]).argmax()].double().reshape(1)
        away = torch.where(path.OF_OCTAVE[:, None] == o, 0, parts)
        away[edge] = observations(
            torch.where(bins[:, None] == o, 0, boundary), groups, len(edge)
        )
        followed, _ = walk(away, frames)
        for mode, lag in enumerate((fixed, followed)):
            shifted = sent[rows] * phase(path.HERTZ[rows], lag)
            weighted = half.weights[rows]
            met = (weighted * half.heard[rows] * shifted.conj()).real.sum(0)
            size = (weighted * shifted.abs() ** 2).sum(0)
            matched[mode, o].index_add_(0, half.index, met.double())
            power[mode, o].index_add_(0, half.index, size.double())
    return matched.cpu().numpy(), power.cpu().numpy()


def ratio(met: np.ndarray, power: np.ndarray) -> np.ndarray:
    return met.sum(2) / np.maximum(power.sum(2), 1e-30)


def evidence(
    heard: torch.Tensor, played: torch.Tensor, live: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    order = live.float().cumsum(0)
    first = order <= order[-1] / 2
    halves = [half_fit(heard, played, m) for m in (live & first, live & ~first)]
    hits = []
    controls = []
    for half, other in zip(halves, reversed(halves), strict=True):
        sent = path.through(half.played * path.CENTRE, other.response)
        hits.append(trial(half, sent))
        controls.append(
            [
                ratio(
                    *trial(
                        half, torch.roll(sent, round(offset * path.RATE / path.HOP), 1)
                    )
                )
                for offset in CONTROL_S
            ]
        )
    test = np.stack(controls)
    signal = np.stack([ratio(*q) for q in hits])
    gain = (signal - test.mean(1)).mean(0)
    variance = np.sqrt((test.std(1) ** 2).sum(0)) / 2
    moved = np.divide(gain, variance, out=np.zeros_like(gain), where=variance > 1e-20)
    met, power = (np.concatenate(rows, 2) for rows in zip(*hits, strict=True))
    left = met - ratio(met, power)[:, :, None] * power
    count = met.shape[2]
    error = np.sqrt((left**2).sum(2) * count / (count - 1))
    apart = met.sum(2) / np.maximum(error, 1e-30)
    sure = np.minimum(moved, apart)
    method = np.argmax(np.sort(sure, 1)[:, -3:].sum(1))
    return gain[method], sure[method]


def accepted(gain: np.ndarray, score: np.ndarray) -> np.ndarray:
    strong = (score > 5) & (gain > 0.15)
    several = (score > 4) & (gain > 0.25)
    mask = strong | ((score > 3.5) & (gain > 0.25))
    mask[0] = False
    if strong[2:].any() or several[2:].sum() > 1:
        return mask
    return np.zeros_like(mask)
