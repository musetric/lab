from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import avg_pool1d

from musetric_toolkit.denoise_audio import spill_path as path

WALK = 0.03e-3
ROUNDS = 10
MOVED = (3, -5, 7, -11, 13, -17, 19, -23, 29, -31)
SURE = 3.0


@dataclass
class Filter:
    response: torch.Tensor
    spill: torch.Tensor
    weights: torch.Tensor
    lag_s: np.ndarray


def observations(
    cross: torch.Tensor, groups: torch.Tensor = path.OF, size: int = path.GROUPS
) -> torch.Tensor:
    frames = cross.shape[1]
    count = max(1, round(frames * path.HOP / path.RATE / path.PIECE_S))
    of = torch.arange(frames) * count // frames
    grouped = torch.zeros(size, frames, dtype=cross.dtype)
    grouped.index_add_(0, groups, cross)
    parts = torch.zeros(size, count, dtype=cross.dtype)
    return parts.index_add_(1, of, grouped)


def walk(parts: torch.Tensor, frames: int) -> tuple[torch.Tensor, np.ndarray]:
    scores = (2 * (parts.T @ path.TURN).real.double().cpu().numpy()) / path.ALIKE
    lags = path.LAGS.cpu().numpy().astype(float)
    penalty = -((lags[:, None] - lags[None]) ** 2) / (2 * WALK**2)
    best = scores[0]
    previous = []
    for row in scores[1:]:
        paths = best[None] + penalty
        previous.append(paths.argmax(1))
        best = paths.max(1) + row
    chosen = [int(best.argmax())]
    for choices in reversed(previous):
        chosen.append(int(choices[chosen[-1]]))
    line = lags[chosen[::-1]]
    centers = (np.arange(len(line)) + 0.5) * frames / len(line)
    interp = np.interp(np.arange(frames), centers, line)
    return torch.as_tensor(interp), line


def phase(hertz: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    angle = (-2 * torch.pi * hertz.double())[:, None] * lag[None]
    return torch.complex(torch.cos(angle).float(), torch.sin(angle).float())


def fit_filter(
    heard: torch.Tensor,
    played: torch.Tensor,
    live: torch.Tensor,
    fixed: torch.Tensor | None = None,
) -> Filter:
    weights = path.weights(heard, live) if fixed is None else fixed
    band = played * path.CENTRE
    current = band
    for _ in range(ROUNDS - 1):
        answer = path.solve(heard, current, weights)
        sent = path.through(band, answer)
        lag, line = walk(observations(weights * heard * sent.conj()), heard.shape[1])
        current = band * phase(path.HERTZ, lag)
        if fixed is None:
            answer = path.solve(heard, current, weights)
            weights = path.weights(heard - path.through(current, answer), live)
    answer = path.solve(heard, current, weights)
    return Filter(answer, path.through(current, answer), weights, line)


def octave_power(spill: torch.Tensor) -> torch.Tensor:
    values = torch.zeros(path.OCTAVES, dtype=torch.float64)
    return values.index_add_(0, path.OCTAVE, (spill.abs() ** 2).sum(1).double())


def group_power(spill: torch.Tensor) -> torch.Tensor:
    values = torch.zeros(path.GROUPS, dtype=torch.float64)
    return values.index_add_(0, path.OF, (spill.abs() ** 2).sum(1).double())


def smooth(values: torch.Tensor) -> torch.Tensor:
    return avg_pool1d(values[None, None], 9, 1, 4, count_include_pad=False)[0, 0]


def comparisons(
    fit: Filter, heard: torch.Tensor, played: torch.Tensor, live: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    levels = []
    groups = []
    for shift in MOVED:
        wrong = torch.roll(played, round(shift * path.RATE / path.HOP), 2)
        other = fit_filter(heard, wrong, live, fit.weights)
        levels.append(octave_power(other.spill))
        groups.append(group_power(other.spill))
        del other
    return torch.stack(groups), torch.stack(levels)


def gains(
    fit: Filter, heard: torch.Tensor, played: torch.Tensor, live: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    groups, chance = comparisons(fit, heard, played, live)
    baseline = smooth(groups.mean(0))
    measured = smooth(group_power(fit.spill)).clamp_min(1e-30)
    share = (1 - baseline / measured).clamp(0, 1)
    net = octave_power(fit.spill) - chance.mean(0)
    scores = net / chance.std(0).clamp_min(1e-30)
    return torch.where(scores[path.OF_OCTAVE] > SURE, share, 0), scores, chance
