# ruff: noqa: PLR2004
from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy import ndimage

WINDOW = 1024
HOP = 441
BANDS = (125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def ranges(mask: np.ndarray) -> np.ndarray:
    edges = np.diff(np.pad(mask.astype(np.int8), 1))
    return np.flatnonzero(edges).reshape(-1, 2)


def db(power: np.ndarray | float) -> np.ndarray:
    return 10 * np.log10(np.maximum(np.asarray(power, np.float64), 0) + 1e-20)


def octaves(mono: np.ndarray, rate: int) -> np.ndarray:
    bins = np.fft.rfftfreq(WINDOW, 1 / rate)
    bands = [(bins >= lo) & (bins < hi) for lo, hi in pairwise(BANDS)]
    padded = np.pad(mono.astype(np.float32), (0, WINDOW))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    taper = np.hanning(WINDOW).astype(np.float32)
    values = []
    for offset in range(0, len(frames), 4000):
        section = frames[offset : offset + 4000] * taper
        power = np.abs(np.fft.rfft(section, axis=1)) ** 2 / np.square(taper).sum()
        values.append(np.stack([power[:, band].mean(axis=1) for band in bands], axis=1))
    return np.concatenate(values)


def level(samples: np.ndarray) -> float:
    return float(db(np.mean(np.square(samples)))) if samples.size else -200.0


def hiss_ranges(audio: np.ndarray, rate: int) -> list[tuple[int, int]]:
    if len(audio) < 8 * WINDOW:
        return []
    power = octaves(audio.mean(axis=1), rate)
    bands = db(ndimage.uniform_filter1d(power, 9, axis=0))[:, 1:6]
    quiet = (bands.max(1) < -102) & (np.ptp(bands, axis=1) < 9) & (bands.min(1) > -150)
    mask = ndimage.binary_closing(np.pad(quiet, 12, mode="edge"), np.ones(12))[12:-12]
    peak = np.abs(audio).max(axis=1)
    reach, gap, width = [round(rate * interval) for interval in (0.060, 0.003, 0.020)]
    result = []
    for i, j in ranges(mask):
        if (j - i) * HOP / rate < 0.3:
            continue
        a, b = int(i) * HOP, min(len(audio), int(j) * HOP)
        quarter = (b - a) // 4
        core = audio[a + quarter : b - quarter]
        threshold = 1.5 * np.quantile(np.abs(core).max(1), 0.9995)
        lo, hi = max(a - reach, 0), min(b + reach, len(audio))
        left = np.flatnonzero(peak[lo : a + reach] > threshold)
        right = np.flatnonzero(peak[b - reach : hi] > threshold)
        start = lo + int(left[-1]) + 1 if len(left) else lo
        end = b - reach + int(right[0]) if len(right) else hi
        if (end - start) / rate < 0.3 or not audio[start:end].any():
            continue
        reference = level(core)
        before = (
            level(audio[max(0, start - gap - width) : start - gap])
            if start > gap
            else -np.inf
        )
        after = (
            level(audio[end + gap : end + gap + width])
            if end + gap < len(audio)
            else -np.inf
        )
        mean = db(octaves(audio[start + gap : end - gap].mean(1), rate)[:-3].mean(0))[
            1:6
        ]
        if (
            mean.max() < -105
            and np.ptp(mean) < 6
            and max(before, after) - reference > 8
        ):
            result.append((start, end))
    return result


def quiet_ranges(
    audio: np.ndarray, rate: int, original: np.ndarray | None = None
) -> list[tuple[int, int]]:
    result = hiss_ranges(audio, rate)
    if original is not None and original.shape == audio.shape:
        for a, b in ranges(~np.any(original, axis=1)):
            if (b - a) / rate >= 0.1 and audio[a:b].any():
                result.append((int(a), int(b)))
    return sorted(result)
