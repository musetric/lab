from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.denoise_audio.fit_spill_timing import gate_types
from musetric_toolkit.denoise_audio.prepare_spill import quiet
from musetric_toolkit.denoise_audio.spill_path import RATE

if TYPE_CHECKING:
    from collections.abc import Sequence

SIZE, HOP, PIECE = 4096, 1024, 2.0
WINDOW = np.hanning(SIZE + 1)[:-1].astype(np.float32)
LOW, HIGH, OCTAVES = 62.5, 8000, 7
FREQUENCY = np.fft.rfftfreq(SIZE, 1 / RATE)
USE = (FREQUENCY >= LOW) & (FREQUENCY < HIGH)
HERTZ = FREQUENCY[USE]
OCTAVE = np.floor(np.log2(HERTZ / LOW)).astype(int)
OFFSETS = np.rint(np.arange(-24, 61, 4) * RATE / 1000).astype(int)
NEARBY = np.rint(np.array([-1.5, 0.0, 1.5]) * RATE / 1000).astype(int)
CONTROLS = (
    0.0,
    1.7,
    2.9,
    4.3,
    6.1,
    8.9,
    11.3,
    15.1,
    19.7,
    24.9,
    31.3,
    -1.9,
    -3.7,
    -5.3,
    -7.9,
    -12.1,
    -16.3,
    -21.1,
    -27.7,
)
SPEECH_LOW = 250
SPEECH = HERTZ >= SPEECH_LOW
SIXTHS = np.flatnonzero(
    np.r_[True, np.diff(np.floor(6 * np.log2(HERTZ[SPEECH] / SPEECH_LOW))) != 0]
)
WOBBLE = np.exp(2j * np.pi * np.arange(-6, 7)[:, None] * 1e-4 * HERTZ[SPEECH]).astype(
    np.complex64
)
MIN_LOOKS, MIN_REST, MIN_EVIDENCE = 4, 0.3, 3.0
MIN_PIECE = 0.5
OPEN_RANGE = 12.0
FLOOR = 1e-30


@dataclass(frozen=True)
class RestLevels:
    at: np.ndarray
    under: np.ndarray
    band: np.ndarray
    lag_samples: np.ndarray


@dataclass(frozen=True)
class RestEvidence:
    rests: RestLevels
    gain: np.ndarray | None
    own: float
    strange: float
    pieces: int
    closed: list[list[float]]


def frequency_groups() -> tuple[np.ndarray, np.ndarray]:
    edges = [LOW]
    while edges[-1] < HIGH:
        here = edges[-1]
        step = np.clip(here * (2 ** (1 / 6) - 1), 22, 100)
        edges.append(here + step)
    sixths = np.searchsorted(edges, HERTZ, side="right")
    starts = np.flatnonzero(np.r_[True, np.diff(sixths * OCTAVES + OCTAVE) != 0])
    return starts, np.flatnonzero(np.r_[True, np.diff(OCTAVE[starts]) != 0])


GROUPS, OCTAVES_AT = frequency_groups()


def quiet_windows(voice: np.ndarray) -> np.ndarray:
    windows = []
    if len(voice) < MIN_REST * RATE:
        return np.empty((0, 2))
    for left, right in quiet(voice):
        count = max(1, int(np.ceil((right - left) / PIECE - 0.2)))
        for start, stop in pairwise(np.linspace(left, right, count + 1)):
            if stop - start >= MIN_REST:
                windows.append((start, stop))
    return np.asarray(windows, dtype=float).reshape(-1, 2)


def spectra(sound: np.ndarray, starts: np.ndarray, *, wrap: bool = False) -> np.ndarray:
    indices = starts[:, None] + np.arange(SIZE)
    if wrap:
        block = sound[indices % len(sound)]
    else:
        valid = (indices >= 0) & (indices < len(sound))
        block = np.where(valid, sound[indices.clip(0, len(sound) - 1)], 0.0)
    return np.fft.rfft(block * WINDOW)[:, USE]


def rest_levels(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    plain = np.add.reduceat(np.square(np.abs(x)).mean(0), GROUPS)
    played = x * weights
    energy = np.add.reduceat(np.square(np.abs(played)).sum(0), GROUPS)
    cross = np.add.reduceat((played.conj() * y).sum(0), GROUPS)
    projected = np.square(np.abs(cross)) / np.maximum(energy, 1e-20)
    room = np.add.reduceat(np.square(np.abs(y)).sum(0), GROUPS)
    score = float((projected / np.maximum(room, 1e-20)).sum())
    ratio = np.add.reduceat(projected, OCTAVES_AT) / np.maximum(
        np.add.reduceat(energy, OCTAVES_AT), 1e-20
    )
    return score, ratio, np.add.reduceat(plain, OCTAVES_AT)


def weights_for(voice: np.ndarray) -> np.ndarray:
    power = np.square(np.abs(voice))
    middle = (len(power) - 1) // 2
    floor = np.partition(power, middle, axis=0)[middle]
    loud = (power / np.maximum(floor, 1e-22)).mean(1)
    usual = max(float(np.partition(loud, middle)[middle]), 1e-22)
    return 1 / np.sqrt(np.maximum(loud / usual, 1))[:, None]


def rest_fit(
    band: np.ndarray,
    starts: np.ndarray,
    voice: np.ndarray,
    lags: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, int]:
    return max(
        (
            (*rest_levels(spectra(band, starts - lag), voice, weights), int(lag))
            for lag in lags
        ),
        key=lambda entry: entry[0],
    )


def controlled_strength(
    band: np.ndarray, starts: np.ndarray, voice: np.ndarray, nominal_lag: int
) -> np.ndarray:
    active = voice[:, SPEECH]
    level = np.square(np.abs(active))
    middle = (len(level) - 1) // 2
    scale = np.maximum(np.partition(level, middle, axis=0)[middle], 1e-22) ** -0.5
    scale = weights_for(active) * scale
    target = active * scale
    scores = []
    for offset in CONTROLS:
        played = (
            spectra(
                band, starts - nominal_lag - round(offset * RATE), wrap=offset != 0
            )[:, SPEECH]
            * scale
        )
        full = np.add.reduceat(np.square(np.abs(played)).sum(0), SIXTHS)
        cross = (played.conj() * target).sum(0)
        turned = np.add.reduceat(cross[None, :] * WOBBLE, SIXTHS, axis=1)
        explained = np.square(np.abs(turned)) / np.maximum(full, 1e-20)
        scores.append(float(explained.sum(1).max()))
    return np.asarray(scores)


def pooled(
    levels: RestLevels,
    tested: list[int],
    scores: list[np.ndarray],
    closed: list[list[float]],
) -> RestEvidence:
    seconds = np.diff(levels.at[tested], axis=1).sum()
    if seconds < MIN_EVIDENCE:
        return RestEvidence(levels, None, 0.0, 0.0, len(tested), closed)
    totals = np.sum(scores, axis=0)
    band = levels.band[2:, tested]
    gain = 10 ** (-levels.under[2:, tested] / 10)
    total = band.sum(1)
    readable = total > np.max(total) * 1e-10
    if not readable.any():
        return RestEvidence(levels, None, 0.0, 0.0, 0, closed)
    estimate = (gain * band).sum(1) / np.maximum(total, FLOOR)
    estimate[~readable] = np.max(estimate[readable])
    return RestEvidence(
        levels,
        10 * np.log10(np.maximum(estimate, FLOOR)),
        float(totals[0]),
        float(totals[1:].max()),
        len(tested),
        closed,
    )


def inspect_rests(
    voice: np.ndarray,
    band: np.ndarray,
    delay_samples: float | None,
    takes: Sequence[Sequence[float]],
    at: np.ndarray | None = None,
) -> RestEvidence:
    windows = quiet_windows(voice) if at is None else np.asarray(at, dtype=float)
    closed, opened = (
        gate_types(voice, [(a, b) for a, b in windows]) if at is None else ([], [])
    )
    ratios, powers, delays, tested, scores, kept = [], [], [], [], [], []
    for a, z in windows:
        starts = np.arange(int(a * RATE), int(z * RATE) - SIZE + 1, HOP)
        if len(starts) < MIN_LOOKS:
            continue
        delay = next(
            (d for start, end, d in takes if start <= (a + z) / 2 < end), delay_samples
        )
        lags = OFFSETS if delay is None else round(delay) + NEARBY
        heard = spectra(voice, starts)
        weights = weights_for(heard)
        target = heard * weights
        score, relative, power, lag = rest_fit(band, starts, target, lags, weights)
        if at is None and z - a > MIN_PIECE and score > 0 and [a, z] in opened:
            loud = 10 * np.log10(np.square(np.abs(heard)).sum(1) + 1e-20)
            if np.ptp(np.percentile(loud, (5, 95))) <= OPEN_RANGE:
                anchor = 0 if delay is None else round(delay)
                controls = controlled_strength(band, starts, heard, anchor)
                tested.append(len(kept))
                scores.append(controls)
        kept.append((a, z))
        ratios.append(relative)
        powers.append(power)
        delays.append(lag)
    levels = RestLevels(
        np.asarray(kept).reshape(-1, 2),
        -10 * np.log10(np.maximum(np.asarray(ratios).reshape(-1, OCTAVES).T, FLOOR)),
        np.asarray(powers).reshape(-1, OCTAVES).T,
        np.asarray(delays, dtype=int),
    )
    return pooled(levels, tested, scores, closed)
