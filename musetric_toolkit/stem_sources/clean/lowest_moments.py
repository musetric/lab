from __future__ import annotations

import itertools

import numpy as np

import musetric_toolkit.denoise_audio.noise_floor as nf

SMOOTH_FRAMES, SMOOTH_BINS, WIDE_BINS = (7, 3, 9)
LOWEST, HIGHER = (0.02, 0.1)
MEAN_OVER_LOWEST, SPREAD_OF_NOISE_DB, MOST_SPREAD_DB = (2.51, 0.88, 1.0)
FROM_HZ, TO_HZ, IN_AN_OCTAVE = (50.0, 20000.0, 3)
LEAST_FRAMES, LIVE_POWER, BINS_AT_ONCE = (400, 1e-13, 256)


def thirds(rate: int) -> list[slice]:
    edges = FROM_HZ * 2 ** (
        np.arange(int(np.log2(min(TO_HZ, rate / 2) / FROM_HZ) * IN_AN_OCTAVE) + 1)
        / IN_AN_OCTAVE
    )
    at, found = (np.round(edges * nf.SIZE / rate).astype(int), [])
    for low, high in itertools.pairwise(at):
        if found and high - found[-1].start < SMOOTH_BINS:
            continue
        begin = found[-1].stop if found else low
        if high > begin:
            found.append(slice(int(begin), int(high)))
    return found


def lowest_of(power: np.ndarray, share: tuple[float, ...]) -> np.ndarray:
    return np.concatenate(
        [
            np.quantile(power[:, at : at + BINS_AT_ONCE], share, axis=0)
            for at in range(0, power.shape[1], BINS_AT_ONCE)
        ],
        1,
    )


def floor_by_lowest(power: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    hertz = np.arange(nf.BINS) * rate / nf.SIZE
    live = power[:, hertz > FROM_HZ].sum(1) > LIVE_POWER
    if live.sum() < LEAST_FRAMES:
        return (np.zeros(nf.BINS, np.float32), np.zeros(nf.BINS, bool))
    even = nf.boxed(power, SMOOTH_FRAMES, 0)
    floor = (
        lowest_of(nf.boxed(even, SMOOTH_BINS, 1)[live], (LOWEST,))[0] * MEAN_OVER_LOWEST
    )
    low, higher = lowest_of(nf.boxed(even, WIDE_BINS, 1)[live], (LOWEST, HIGHER))
    spread, known = (
        10 * np.log10(np.maximum(higher, nf.TINY) / np.maximum(low, nf.TINY))
        - SPREAD_OF_NOISE_DB,
        np.zeros(nf.BINS, bool),
    )
    for third in thirds(rate):
        known[third] = np.median(spread[third]) < MOST_SPREAD_DB
    return (floor.astype(np.float32), known)
