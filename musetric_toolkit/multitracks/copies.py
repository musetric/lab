import itertools
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

RATE = 44100
BEFORE = 32
AFTER = 96
RIDGE = 1e-6
SIZE = 2048
HOP = 512
EDGES_HZ = (0, 250, 500, 1000, 2000, 4000, 8000, RATE / 2)
COURSE_FRAMES = 6
LOOSENESS = 0.1
MOST = 3.0
FADE = RATE // 100
WINDOW = np.sqrt(np.hanning(SIZE + 1)[:SIZE])


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    late: int


def delayed(voice: np.ndarray, span: Span) -> np.ndarray:
    first, last = span.start - span.late - AFTER + 1, span.end - span.late + BEFORE
    padded = np.pad(
        voice[max(first, 0) : last], (max(-first, 0), max(last - len(voice), 0))
    )
    return np.lib.stride_tricks.sliding_window_view(padded, BEFORE + AFTER)[:, ::-1]


def frames(samples: np.ndarray) -> np.ndarray:
    padded = np.pad(samples, SIZE)
    return np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::HOP] * WINDOW, axis=1
    )


def joined(spectra: np.ndarray, length: int) -> np.ndarray:
    total = np.zeros(length + 3 * SIZE)
    for index, piece in enumerate(np.fft.irfft(spectra, SIZE, axis=1) * WINDOW):
        total[index * HOP : index * HOP + SIZE] += piece
    return total[SIZE : SIZE + length] * 2 * HOP / SIZE


def course(values: np.ndarray) -> np.ndarray:
    weights = np.hanning(2 * COURSE_FRAMES + 3)[1:-1]
    return np.convolve(values, weights / weights.sum())[COURSE_FRAMES:-COURSE_FRAMES]


def moving_gains(heard: np.ndarray, copy: np.ndarray) -> np.ndarray:
    gains, rest = np.ones(copy.shape), heard - copy
    edges = [round(hertz * SIZE / RATE) for hertz in (*EDGES_HZ[:-1], EDGES_HZ[-1])]
    edges[-1] += 1
    for low, high in itertools.pairwise(edges):
        shared = course((rest[:, low:high] * copy[:, low:high].conj()).sum(1).real)
        own = course((np.abs(copy[:, low:high]) ** 2).sum(1))
        others = course((np.abs(rest[:, low:high]) ** 2).mean(1)) / (3 * LOOSENESS**2)
        gains[:, low:high] = (1 + shared / (own + others + 1e-9 * own.max() + 1e-30))[
            :, None
        ]
    return np.clip(gains, 0, MOST)


def followed(heard: np.ndarray, copy: np.ndarray) -> np.ndarray:
    spectra = frames(copy)
    return joined(moving_gains(frames(heard), spectra) * spectra, len(copy))


def faded(copy: np.ndarray) -> np.ndarray:
    slope = np.minimum(1, (np.arange(len(copy)) + 0.5) / FADE)
    return copy * slope * slope[::-1]


def one_filter(pieces: list[np.ndarray], inputs: list[np.ndarray]) -> list[np.ndarray]:
    gram = sum(each.T @ each for each in inputs)
    cross = sum(each.T @ piece for each, piece in zip(inputs, pieces, strict=False))
    gram[np.diag_indices(len(gram))] += RIDGE * np.trace(gram) / len(gram)
    found = np.linalg.solve(gram, cross)
    return [each @ found for each in inputs]


def fitted(pieces: list[np.ndarray], inputs: list[np.ndarray]) -> list[np.ndarray]:
    return [
        faded(followed(piece, copy))
        for piece, copy in zip(pieces, one_filter(pieces, inputs), strict=False)
    ]


def subtract(
    audio: np.ndarray, references: Iterable[tuple[np.ndarray, list[list[int]]]]
) -> np.ndarray:
    total = np.zeros_like(audio)
    for voice, times in references:
        spans = [Span(*v) for v in times]
        inputs = [delayed(voice, span) for span in spans]
        copy = np.zeros_like(audio)
        for i in range(audio.shape[1]):
            target = [audio[span.start : span.end, i] for span in spans]
            for span, data in zip(spans, fitted(target, inputs), strict=False):
                copy[span.start : span.end, i] += data
        total += copy
    return audio - total
