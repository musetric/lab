# ruff: noqa: PLR2004
from __future__ import annotations

import numpy as np
from scipy.signal import istft, resample_poly, stft

OF_BAND = "song"
RATE, LESS = (44100, 42)
LOW_RATE = RATE // LESS
SIZE, HOP = (1024, 256)
LOWEST_HZ, HIGHEST_HZ, EDGE_HZ = (30.0, 250.0, 20.0)
MIDDLE_LATE_S = 0.007
PASSES, BESIDE_BINS, FOLD_S = (12, 1, 4.0)
OPEN_DB = -30.0


def spectra(wave: np.ndarray) -> np.ndarray:
    return stft(
        wave, LOW_RATE, nperseg=SIZE, noverlap=SIZE - HOP, boundary="zeros", padded=True
    )[2]


def over_bins(values: np.ndarray, reach: int) -> np.ndarray:
    window = np.hanning(2 * reach + 3)[1:-1]
    return np.apply_along_axis(np.convolve, 0, values, window / window.sum(), "same")


def open_frames(voice: np.ndarray, count: int) -> np.ndarray:
    step = HOP * LESS
    power = np.square(
        np.pad(voice, (0, max(0, count * step - len(voice))))[: count * step]
        .reshape(count, step)
        .astype(np.float64)
    ).mean(1)
    loud = np.percentile(power[power > 1e-10], 85)
    level = np.convolve(power, np.ones(3) / 3, "same")
    return level > loud * 10 ** (OPEN_DB / 10)


def fitted(ours: np.ndarray, theirs: np.ndarray, frames: np.ndarray) -> np.ndarray:
    hertz = np.fft.rfftfreq(SIZE, 1 / LOW_RATE)[:, None]
    straight = np.exp(2j * np.pi * hertz * MIDDLE_LATE_S)
    ours, theirs, gain = (
        ours[:, frames],
        theirs[:, frames],
        np.zeros((len(hertz), 1), np.complex128),
    )
    for _ in range(PASSES):
        left = over_bins(np.abs(ours - gain * theirs) ** 2, 1)
        weight = 1 / np.maximum(
            left, np.percentile(left, 20, axis=1, keepdims=True) + 1e-12
        )
        cross = over_bins(
            (ours * theirs.conj() * weight).sum(1, keepdims=True) * straight,
            BESIDE_BINS,
        )
        power = over_bins(
            (np.abs(theirs) ** 2 * weight).sum(1, keepdims=True), BESIDE_BINS
        )
        gain = cross / np.maximum(power, 1e-09) * straight.conj()
    return gain


def low_leak(voice: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, dict]:
    ours, theirs = (
        spectra(resample_poly(wave.astype(np.float64), 1, LESS))
        for wave in (voice, band)
    )
    alive = open_frames(voice, ours.shape[1])
    fold = (np.arange(ours.shape[1]) * HOP / LOW_RATE // FOLD_S).astype(int) % 2
    halves = [fitted(ours, theirs, alive & (fold == half)) for half in (0, 1)]
    both = over_bins((halves[0] * halves[1].conj()).real, BESIDE_BINS)
    each = over_bins((np.abs(halves[0]) ** 2 + np.abs(halves[1]) ** 2) / 2, BESIDE_BINS)
    agreed = np.clip(both / np.maximum(each, 1e-20), 0, 1)
    hertz = np.fft.rfftfreq(SIZE, 1 / LOW_RATE)
    inside = np.interp(
        hertz,
        (
            LOWEST_HZ - EDGE_HZ / 2,
            LOWEST_HZ + EDGE_HZ / 2,
            HIGHEST_HZ - EDGE_HZ,
            HIGHEST_HZ + EDGE_HZ,
        ),
        (0, 1, 1, 0),
    )[:, None]
    held = (
        np.where(fold == 0, halves[1] * theirs, halves[0] * theirs)
        * agreed
        * inside
        * np.convolve(alive, np.ones(3) / 3, "same")
    )
    made = istft(held, LOW_RATE, nperseg=SIZE, noverlap=SIZE - HOP)[1]
    whole = resample_poly(made, LESS, 1)[: len(voice)]
    taken = np.pad(whole, (0, max(0, len(voice) - len(whole)))).astype(np.float32)
    told = {
        f"{low}-{high}": [
            round(float(agreed[(hertz >= low) & (hertz < high)].mean()), 2),
            round(
                float(
                    20
                    * np.log10(
                        np.abs(halves[0] + halves[1])[
                            (hertz >= low) & (hertz < high)
                        ].mean()
                        / 2
                        + 1e-09
                    )
                ),
                1,
            ),
        ]
        for low, high in ((40, 58), (58, 80), (80, 125), (125, 180), (180, 250))
    }
    return (taken, told)
