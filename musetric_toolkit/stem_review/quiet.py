from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft, rfftfreq

from musetric_toolkit.stem_review.sustained import RATE, SCALE

STRIDE = RATE // 4
SIZE = 2048
HOP = SIZE // 2
BATCH = 96
LEVEL_LOW = -97.0
LEVEL_HIGH = -74.0
AUDIBLE_MAX = -88.0
UPPER_HZ = 18000
VOICE_LOW = 85
MIN_SHARE = 0.68
MINIMUM_BLOCKS = 12
GUARD = 2
MAX_DEV = 0.85
DEPTH_DB = 24.0
RAMP = RATE // 5
DIMS = 2


@dataclass(frozen=True)
class QuietResult:
    candidate: np.ndarray
    removed: np.ndarray
    regions: list[dict]


def detect(pcm: np.ndarray) -> np.ndarray:
    n = len(pcm) // STRIDE
    levels = np.full(n, np.nan)
    analysis = np.hanning(SIZE)
    weight = 2 / (SIZE * (analysis**2).sum())
    hz = rfftfreq(SIZE, 1 / RATE)
    for first in range(0, n, BATCH):
        end = min(n, first + BATCH)
        audio = (
            pcm[first * STRIDE : end * STRIDE].reshape(end - first, STRIDE, -1) / SCALE
        )
        block = 10 * np.log10(np.mean(audio * audio, axis=(1, 2)) + 1e-20)
        possible = np.flatnonzero((block > LEVEL_LOW) & (block < LEVEL_HIGH))
        if not possible.size:
            continue
        samples = audio[possible].transpose(0, 2, 1)
        frames = np.lib.stride_tricks.sliding_window_view(samples, SIZE, axis=-1)
        frames = np.concatenate((frames[:, :, ::HOP], frames[:, :, -1:]), axis=2)
        power = np.abs(rfft(frames * analysis, axis=-1)) ** 2 * weight
        low = power[:, :, :, hz < UPPER_HZ].sum(-1)
        audible = power[:, :, :, (hz >= VOICE_LOW) & (hz < UPPER_HZ)].sum(-1)
        total = power.sum(-1)
        safe = np.all(
            (audible < 10 ** (AUDIBLE_MAX / 10)) & (low <= (1 - MIN_SHARE) * total),
            axis=(1, 2),
        )
        levels[first + possible[safe]] = block[possible[safe]]
    return levels


def quiet_cut(pcm: np.ndarray) -> QuietResult:
    if (
        pcm.ndim != DIMS
        or pcm.dtype != np.int32
        or not len(pcm)
        or pcm.shape[1] not in (1, 2)
        or pcm.min() < -SCALE
        or pcm.max() >= SCALE
    ):
        raise ValueError("Expected signed PCM24 with channels last")
    levels = detect(pcm)
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(levels), False]))
    removed = np.zeros_like(pcm)
    regions = []
    for a, b in edges.reshape(-1, 2):
        if b - a < MINIMUM_BLOCKS:
            continue
        middle = np.median(levels[a:b])
        if np.max(abs(levels[a:b] - middle)) > MAX_DEV:
            continue
        start = int(a + GUARD) * STRIDE
        stop = int(b - GUARD) * STRIDE
        gain = np.ones(stop - start)
        gain[:RAMP] = np.sin(np.linspace(0, np.pi / 2, RAMP)) ** 2
        gain[-RAMP:] = gain[:RAMP][::-1]
        gain *= 1 - 10 ** (-DEPTH_DB / 20)
        removed[start:stop] = np.rint(pcm[start:stop] * gain[:, None]).astype(np.int32)
        regions.append(
            dict(start_frame=start, end_frame=stop, median_dbfs=round(float(middle), 2))
        )
    return QuietResult(pcm - removed, removed, regions)
