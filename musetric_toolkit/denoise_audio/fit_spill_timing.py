# ruff: noqa: PLR2004
from itertools import pairwise

import numpy as np

from musetric_toolkit.denoise_audio import band_time, tensors
from musetric_toolkit.denoise_audio.spill_path import RATE

WINDOW, STEP = 4096, 1024
HANN = np.hanning(WINDOW)
FREQUENCIES = np.fft.rfftfreq(WINDOW, 1 / RATE)
LOW = (FREQUENCIES > 75) & (FREQUENCIES < 200)
MID = (FREQUENCIES > 60) & (FREQUENCIES < 8000)
TOP = np.searchsorted(FREQUENCIES, np.arange(11000, 18001, 500))
MIN_DEPTH = 6
LAG_RADIUS = round(0.15 * RATE)
MERGE_S = 3e-4
MIN_PEAK = 5.5


def db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-30))


def levels(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = (len(mono) - WINDOW) // STEP
    low = np.zeros((frames, int(LOW.sum())), np.float32)
    high = np.zeros((frames, len(TOP) - 1), np.float32)
    loud = np.zeros(frames)
    views = np.lib.stride_tricks.sliding_window_view(mono, WINDOW)[::STEP]
    for i in range(0, frames, 512):
        part = slice(i, min(i + 512, frames))
        power = np.abs(np.fft.rfft(views[part] * HANN, axis=1)) ** 2
        low[part] = db(power[:, LOW])
        high[part] = db(np.add.reduceat(power, TOP, axis=1)[:, :-1])
        loud[part] = db(power[:, MID].sum(1))
    return low, high, loud


def frame(seconds: float) -> int:
    return int((seconds * RATE - WINDOW / 2) / STEP)


def gate_types(
    mono: np.ndarray, rests: list[tuple[float, float]]
) -> tuple[list[list[float]], list[list[float]]]:
    if not rests:
        return [], []
    low, high, loud = levels(mono)
    singing = loud > np.percentile(loud, 95) - 30
    for start, end in rests:
        singing[max(0, frame(start) - 1) : frame(end) + 2] = False
    under = singing & (db((10 ** (low / 10)).sum(1)) < loud - 25)
    quiet = []
    opened = []
    for start, end in rests:
        i, j = max(0, frame(start + 0.12)), frame(end - 0.10) + 1
        if j - i < 2:
            continue
        near = slice(max(0, frame(start - 4)), frame(end + 4))
        depth = []
        if under[near].sum() > 12:
            room = np.median(low[near][under[near]], 0)
            depth.append(float(np.median(room - np.median(low[i:j], 0))))
        if singing[near].sum() > 30:
            room = np.percentile(high[near][singing[near]], 10, 0)
            depth.append(float(np.median(room - np.median(high[i:j], 0))))
        if depth:
            group = quiet if round(min(depth), 1) >= MIN_DEPTH else opened
            group.append([float(start), float(end)])
    return quiet, opened


def gated(mono: np.ndarray, rests: list[tuple[float, float]]) -> list[list[float]]:
    return gate_types(mono, rests)[0]


def delay_peak(mono: np.ndarray, band: np.ndarray) -> tuple[int, float]:
    width = RATE * 2
    window = np.hanning(width)
    total = np.zeros(2 * LAG_RADIUS + 1)
    size = 2 * width
    freq = np.fft.rfftfreq(size, 1 / RATE)
    mask = (freq > 250) & (freq < 8000)
    for start in range(0, len(mono) - width + 1, RATE):
        section = slice(start, start + width)
        x = np.fft.rfft(mono[section] * window, size)
        y = np.fft.rfft(band[section] * window, size)
        cross = x * y.conj()
        cross /= np.maximum(np.abs(cross), 1e-14)
        corr = np.fft.irfft(cross * mask, size)
        central = np.r_[corr[-LAG_RADIUS:], corr[: LAG_RADIUS + 1]]
        scale = max(float(np.median(np.abs(central))) / 0.6745, 1e-12)
        total += central / max(scale, float(np.max(np.abs(central))) / 12)
    index = int(np.argmax(np.abs(total)))
    spread = max(float(np.median(np.abs(total))) / 0.6745, 1e-12)
    return index - LAG_RADIUS, float(abs(total[index]) / spread)


def locate(
    mono: np.ndarray, band: np.ndarray, rests: list[tuple[float, float]]
) -> tuple[list[list], dict]:
    takes = band_time.takes_in(mono, band, rests, str(tensors.DEVICE))
    end = len(mono) / RATE
    if not takes:
        lag, peak = delay_peak(mono, band)
        return ([[0.0, end, lag]] if peak > MIN_PEAK else []), dict(
            timing="weighted_correlation", peak=peak, peak_samples=lag
        )
    boundaries = [0.0, *((a.end + b.start) / 2 for a, b in pairwise(takes)), end]
    spans = []
    for t, (a, b) in zip(takes, pairwise(boundaries), strict=True):
        if spans and abs(spans[-1][2] / RATE - t.late) < MERGE_S:
            spans[-1][1] = float(b)
        else:
            spans.append([float(a), float(b), round(t.late * RATE)])
    return spans, dict(
        timing="vocal_rests", independent_pieces=sum(t.pieces for t in takes)
    )
