# ruff: noqa: PLR2004
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import cached_property

import numpy as np

RATE = 16000
HOP = 160
SIZE = 1024
SPECTRUM = 4 * SIZE
LOWEST_HZ = 70
HIGHEST_HZ = 900
STEPS = 60
REACH = 6
UNVOICED = 0.45
STEP_COST = 0.02
STATE_COST = 0.3
JUMP_COST = 0.6
BLOCK = 2048
RANGE_DB = 24
SPAN = 1600
SPAN_FRAMES = SPAN // HOP
MEL_SIZE = 512
MEL_BANDS = 24
MEL_RANGE_HZ = (150, 7000)
PERIOD = 64
WARPED_FRAMES = 26
BETWEEN_HZ = (700, 3500)
SILENCE = 1e-14


def decoded(ffmpeg: str, path, rate: int = RATE, channels: int = 1) -> np.ndarray:
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        str(channels),
        "-ar",
        str(rate),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout  # noqa: S603
    return np.frombuffer(raw, "<f4").reshape(-1, channels).astype(np.float64)


def decibels(power) -> np.ndarray:
    return 10 * np.log10(np.asarray(power) + SILENCE)


def runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(
        np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    ).reshape(-1, 2)


def smoothed(values: np.ndarray, reach: int) -> np.ndarray:
    return np.convolve(
        np.pad(values, reach, mode="edge"),
        np.ones(2 * reach + 1) / (2 * reach + 1),
        "valid",
    )


def windows(samples: np.ndarray, size: int) -> np.ndarray:
    padded = np.concatenate([np.zeros(size // 2), samples, np.zeros(size // 2)])
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP]


WINDOW = np.hanning(SIZE)
WINDOW_SHAPE = np.fft.irfft(np.abs(np.fft.rfft(WINDOW, SPECTRUM)) ** 2)[:SIZE]
WINDOW_SHAPE = np.maximum(WINDOW_SHAPE / WINDOW_SHAPE[0], 0.05)
GRID = LOWEST_HZ * 2 ** (
    np.arange(int(STEPS * np.log2(HIGHEST_HZ / LOWEST_HZ))) / STEPS
)


def autocorrelation(frames: np.ndarray) -> np.ndarray:
    weighted = frames * WINDOW
    weighted = weighted - weighted.mean(1, keepdims=True)
    return np.fft.irfft(np.abs(np.fft.rfft(weighted, SPECTRUM, axis=1)) ** 2, axis=1)[
        :, :SIZE
    ]


def periodicities(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames, lags = (windows(samples, SIZE), RATE / GRID)
    whole = np.floor(lags).astype(int)
    part = lags - whole
    found, level = (
        np.empty((len(frames), len(GRID)), np.float32),
        np.empty(len(frames)),
    )
    for start in range(0, len(frames), BLOCK):
        values = autocorrelation(frames[start : start + BLOCK])
        level[start : start + BLOCK] = decibels(values[:, 0] / (WINDOW**2).sum())
        values = values / (values[:, :1] + 1e-12) / WINDOW_SHAPE
        found[start : start + BLOCK] = (1 - part) * values[:, whole] + part * values[
            :, np.minimum(whole + 1, SIZE - 1)
        ]
    return (found, level)


def advance(before: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(score)
    padded = np.concatenate(
        [np.full(REACH, -1000000000.0), before[:count], np.full(REACH, -1000000000.0)]
    )
    near = np.lib.stride_tricks.sliding_window_view(
        padded, 2 * REACH + 1
    ) - STEP_COST * np.abs(np.arange(-REACH, REACH + 1))
    choice = near.argmax(1)
    best, origin = (near[np.arange(count), choice], np.arange(count) + choice - REACH)
    loudest = int(before[:count].argmax())
    for value, state in (
        (before[count] - STATE_COST, count),
        (before[loudest] - JUMP_COST, loudest),
    ):
        taken = value > best
        best, origin = (np.where(taken, value, best), np.where(taken, state, origin))
    stay, leave = (before[count], before[loudest] - STATE_COST)
    after = np.append(best + score, max(stay, leave) + UNVOICED)
    return (after, np.append(origin, count if stay >= leave else loudest))


def best_path(scores: np.ndarray) -> np.ndarray:
    origins = np.zeros((len(scores), scores.shape[1] + 1), np.int32)
    state = np.append(scores[0], UNVOICED)
    for index in range(1, len(scores)):
        state, origins[index] = advance(state, scores[index])
    path = np.empty(len(scores), np.int32)
    current = int(state.argmax())
    for index in range(len(scores) - 1, -1, -1):
        path[index] = current
        current = origins[index, current]
    return path


@dataclass(frozen=True)
class Pitch:
    hz: np.ndarray
    periodicity: np.ndarray
    level: np.ndarray

    @cached_property
    def voiced(self) -> np.ndarray:
        return (self.hz > 0) & (self.level > self.level.max() - RANGE_DB)


def refined(samples: np.ndarray, hz: np.ndarray) -> np.ndarray:
    frames, found = (windows(samples, SIZE), hz.copy())
    voiced = np.flatnonzero(hz > 0)
    for start in range(0, len(voiced), BLOCK):
        chosen = voiced[start : start + BLOCK]
        rows = np.arange(len(chosen))
        values = autocorrelation(frames[chosen]) / WINDOW_SHAPE
        lags = RATE / hz[chosen]
        spans = np.maximum(2, (0.04 * lags).astype(int))
        offsets = np.arange(-spans.max(), spans.max() + 1)
        places = np.clip(np.round(lags).astype(int)[:, None] + offsets, 1, SIZE - 2)
        near = np.where(
            np.abs(offsets) <= spans[:, None],
            np.take_along_axis(values, places, 1),
            -np.inf,
        )
        peak = places[rows, near.argmax(1)]
        left, middle, right = (
            values[rows, peak - 1],
            values[rows, peak],
            values[rows, peak + 1],
        )
        found[chosen] = RATE / (
            peak
            + np.clip(
                0.5 * (left - right) / (left - 2 * middle + right + 1e-12), -0.5, 0.5
            )
        )
    return found


def pitch_of(samples: np.ndarray) -> Pitch:
    found, level = periodicities(samples)
    path = best_path(found + 0.01 * np.log2(GRID / GRID[-1]))
    voiced = path < len(GRID)
    place = np.minimum(path, len(GRID) - 1)
    hz = refined(samples, np.where(voiced, GRID[place], 0.0))
    return Pitch(hz, np.where(voiced, found[np.arange(len(found)), place], 0.0), level)


def interpolated(samples: np.ndarray, positions: np.ndarray) -> np.ndarray:
    whole = np.floor(positions).astype(int)
    inside = (whole >= 1) & (whole + 2 < len(samples))
    whole, part = (whole[inside], (positions - whole)[inside])
    before, here, after, later = (samples[whole + shift] for shift in (-1, 0, 1, 2))
    return here + 0.5 * part * (
        after
        - before
        + part
        * (
            2 * before
            - 5 * here
            + 4 * after
            - later
            + part * (3 * (here - after) + later - before)
        )
    )


def constant_pitch(samples: np.ndarray, hz: np.ndarray, start: int) -> np.ndarray:
    times = np.arange(start, start + len(hz)) * HOP / RATE
    fine = np.arange(int(times[0] * RATE), int(times[-1] * RATE)) / RATE
    phase = np.cumsum(np.interp(fine, times, smoothed(hz, 2))) / RATE
    even = np.arange(phase[0], phase[-1], 1 / PERIOD)
    return interpolated(samples, np.interp(even, phase, fine) * RATE)


def between_share(piece: np.ndarray, periods: int, hz: float) -> float:
    power = np.abs(np.fft.rfft(piece * np.hanning(len(piece)))) ** 2
    low, high = (
        max(2, int(np.ceil(BETWEEN_HZ[0] / hz))),
        max(3, min(31, int(BETWEEN_HZ[1] / hz))),
    )
    whole = inside = 0.0
    for harmonic in range(low, high + 1):
        place = harmonic * periods
        whole += power[place - periods // 2 : place + periods // 2 + 1].sum()
        inside += power[place - 2 : place + 3].sum()
    return float(decibels(max(whole - inside, 0) / max(whole, SILENCE)))


def between_harmonics(samples: np.ndarray, pitch: Pitch) -> np.ndarray:
    steady = (pitch.hz > 0) & (pitch.level > pitch.level.max() - 20)
    octaves = np.log2(np.maximum(pitch.hz, 1))
    steady &= np.abs(np.diff(octaves, append=octaves[-1])) <= 0.05
    shares = []
    for start, end in runs(steady):
        if end - start < WARPED_FRAMES:
            continue
        hz = pitch.hz[start:end]
        even = constant_pitch(samples, hz, start)
        periods = max(round(np.median(hz) * WARPED_FRAMES * HOP / RATE), 16)
        length = periods * PERIOD
        shares += [
            between_share(even[place : place + length], periods, float(np.median(hz)))
            for place in range(0, len(even) - length + 1, length // 2)
        ]
    return np.array(shares)


def mel_bank() -> np.ndarray:

    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges = 700 * (
        10 ** (np.linspace(*map(mel, MEL_RANGE_HZ), MEL_BANDS + 2) / 2595) - 1
    )
    hz = np.fft.rfftfreq(MEL_SIZE, 1 / RATE)
    rising = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
    return np.clip(np.minimum(rising, falling), 0, None)


MEL_BANK = mel_bank()


def mel_power(samples: np.ndarray) -> np.ndarray:
    frames, found = (windows(samples, MEL_SIZE), [])
    for start in range(0, len(frames), BLOCK):
        found.append(
            np.abs(
                np.fft.rfft(
                    frames[start : start + BLOCK] * np.hanning(MEL_SIZE), axis=1
                )
            )
            ** 2
            @ MEL_BANK.T
        )
    return np.concatenate(found)


def span_levels(samples: np.ndarray, span: int = SPAN) -> np.ndarray:
    count = len(samples) // span
    return decibels((samples[: count * span].reshape(count, span) ** 2).mean(1))


def active_spans(levels: np.ndarray) -> np.ndarray:
    return levels > levels.max() - RANGE_DB


@dataclass(frozen=True)
class Voice:
    samples: np.ndarray

    @cached_property
    def pitch(self) -> Pitch:
        return pitch_of(self.samples)

    @cached_property
    def words(self) -> np.ndarray:
        power = mel_power(self.samples)
        return decibels(
            np.maximum(power, np.percentile(power.sum(1), 99) / MEL_BANDS * 0.0001)
        )

    @cached_property
    def active(self) -> np.ndarray:
        return active_spans(span_levels(self.samples))
