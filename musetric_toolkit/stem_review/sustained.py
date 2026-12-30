from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

RATE = 44100
SIZE = 2048
HOP = 512
PAD = SIZE // 2
SCALE = 1 << 23
SECONDS = 12
CONTEXT = RATE
CHANNELS = (1, 2)
MATRIX = 2
FLOOR = 1e-16
FLOOR_ENERGY = 1e-9
MAX_CUT = 0.37
MINIMUM_HZ = 1600
MAXIMUM_HZ = 12500
MINIMUM_ACTIVE_SAMPLES = RATE // 8
WINDOW = np.sqrt(np.hanning(SIZE + 1)[:-1]).astype(np.float32)


@dataclass(frozen=True)
class Reduction:
    voice: np.ndarray
    removed: np.ndarray
    changed_frames: int
    peak_steps: int
    rejected: bool


def stability(power: np.ndarray, activity: float) -> np.ndarray:
    corr = irfft(power, axis=1)
    energy = np.maximum(corr[:, 0], FLOOR)
    peak = corr[:, RATE // 750 : RATE // 75].max(1)
    periodicity = np.clip((peak / energy - 0.52) / 0.20, 0, 1)
    level = np.clip((energy / (SIZE / 2)) / max(activity, FLOOR) - 1, 0, 1)
    supported = minimum_filter1d(periodicity * level, size=13, mode="constant")
    return uniform_filter1d(supported, 9, mode="constant")


def margins(power: np.ndarray) -> np.ndarray:
    local = uniform_filter1d(power, 11, axis=0)
    peak = maximum_filter1d(local, 7, axis=1)
    neighborhood = uniform_filter1d(local, 29, axis=1)
    guard = np.clip(2.6 - peak / np.maximum(neighborhood, FLOOR), 0, 1)
    floor = np.percentile(local, 20, axis=0).astype(np.float32)
    ceiling = np.percentile(local, 75, axis=0).astype(np.float32)
    enough = np.clip(3.5 - ceiling / np.maximum(floor, FLOOR), 0, 1)
    total = float(
        np.median(
            floor[round(MINIMUM_HZ * SIZE / RATE) : round(MAXIMUM_HZ * SIZE / RATE)]
        )
    ) / (SIZE / 2)
    if total < FLOOR_ENERGY:
        return np.zeros_like(power)
    energy = np.maximum(local, FLOOR)
    varying = np.abs(power - local)
    spread = uniform_filter1d(varying, 11, axis=0) / energy
    textured = np.clip((spread - 0.21) / 0.36, 0, 1)
    support = np.clip(floor[None, :] / np.maximum(local, FLOOR), 0, 1)
    return guard * support * enough[None, :] * textured


def extract(block: np.ndarray, activity: float) -> np.ndarray:
    wave = np.pad(block.astype(np.float32) / SCALE, ((PAD, PAD), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(wave, SIZE, axis=0)[::HOP]
    spectrum = rfft(frames * WINDOW, axis=2)
    power = np.square(np.abs(spectrum)).mean(1)
    stable = stability(power, activity)
    if not stable.any():
        return np.zeros_like(block)
    bins = np.fft.rfftfreq(SIZE, d=1 / RATE)
    edges = np.minimum((bins - MINIMUM_HZ) / 600, (MAXIMUM_HZ - bins) / 1500)
    blend = MAX_CUT * stable[:, None] * margins(power) * np.clip(edges, 0, 1)
    estimate = irfft(spectrum * blend.astype(np.float32)[:, None, :], axis=2)
    delta = np.zeros_like(wave)
    for n, part in enumerate(estimate):
        delta[n * HOP : n * HOP + SIZE] += part.T * WINDOW[:, None] * 0.5
    return np.rint(delta[PAD : PAD + len(block)] * SCALE).astype(np.int32)


def reduce_sustained(samples: np.ndarray, rate: int) -> Reduction:
    if (
        samples.dtype != np.int32
        or samples.ndim != MATRIX
        or samples.shape[1] not in CHANNELS
        or rate != RATE
        or len(samples) < MINIMUM_ACTIVE_SAMPLES
        or samples.min() < -SCALE
        or samples.max() >= SCALE
    ):
        raise ValueError("Use isolated 44100 Hz PCM24 samples in an int32 array")
    hop = rate // 20
    loud = samples[: len(samples) // hop * hop].astype(np.float32) / SCALE
    activity = (
        float(np.square(loud.reshape(len(loud) // hop, -1)).mean(1).max()) * 0.004
    )
    removed = np.zeros_like(samples)
    step = SECONDS * rate
    for start in range(0, len(samples), step):
        end = min(start + step, len(samples))
        left = max(0, start - CONTEXT)
        right = min(len(samples), end + CONTEXT)
        delta = extract(samples[left:right], activity)[start - left : end - left]
        if len(delta):
            edge = min(len(delta) // 2, SIZE)
            if edge:
                weight = np.sin(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
                delta[:edge] = np.rint(delta[:edge] * weight)
                delta[-edge:] = np.rint(delta[-edge:] * weight[::-1])
            removed[start:end] = delta
    voice = samples - removed
    rejected = bool(voice.min() < -SCALE or voice.max() >= SCALE)
    if rejected:
        removed.fill(0)
        voice = samples.copy()
    return Reduction(
        voice,
        removed,
        int(np.any(removed, axis=1).sum()),
        int(np.abs(removed).max()),
        rejected,
    )
