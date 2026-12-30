from __future__ import annotations

import numpy as np

RATE = 44100
MILLISECONDS = 15
RIDGE = 0.0001
DECIMALS = 7


def taps_of(milliseconds: float) -> int:
    return round(milliseconds * RATE / 1000)


def fft_size(samples: int, taps: int) -> int:
    return 1 << int(np.ceil(np.log2(samples + taps)))


def fitted(dry: np.ndarray, wet: np.ndarray, taps: int, lead_in: int = 0) -> np.ndarray:
    size = fft_size(len(dry), taps)
    late = np.concatenate([np.zeros(lead_in), wet])[: len(dry)]
    source = np.fft.rfft(dry, size)
    own = np.fft.irfft(np.abs(source) ** 2, size)[:taps]
    cross = np.fft.irfft(np.fft.rfft(late, size) * np.conj(source), size)[:taps]
    matrix = own[np.abs(np.subtract.outer(np.arange(taps), np.arange(taps)))]
    matrix[np.diag_indices(taps)] *= 1 + RIDGE
    return np.linalg.solve(matrix, cross)


def applied(
    samples: np.ndarray, coefficients: np.ndarray, lead_in: int = 0
) -> np.ndarray:
    size = fft_size(len(samples), len(coefficients))
    return np.fft.irfft(
        np.fft.rfft(coefficients, size) * np.fft.rfft(samples, size), size
    )[lead_in : len(samples)]


def left_db(wet: np.ndarray, fit: np.ndarray) -> float:
    heard = wet[: len(fit)]
    return float(10 * np.log10(np.sum((heard - fit) ** 2) / np.sum(heard**2)))


def written(coefficients: np.ndarray) -> str:
    return " ".join(f"{value:.{DECIMALS}f}" for value in coefficients)


def read(text: str) -> np.ndarray:
    return np.array(text.split(), float)
