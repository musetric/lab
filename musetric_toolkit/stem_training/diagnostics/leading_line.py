from __future__ import annotations

import numpy as np

from musetric_toolkit.stem_training.song_unet import RATE

WINDOW, HOP, AT_ONCE = (4096, 1024, 400)

FRAME_S, BIN = (HOP / RATE, RATE / WINDOW)

LOW, HIGH, STEP_CENTS, UP_TO, HEARD_UP_TO = (100, 1000, 20, 5000, 10000)

LOBE_BINS, LOBE_PART, AS_GOOD, FIRST_DB = (2, 0.0175, 0.85, -25)

FINE_PARTIALS, SOUNDS_DB = (6, -40)

JUMP_CENTS, BRIDGED, WITHIN_S = (100, 2, 0.5)


def weights_of(hertz: np.ndarray) -> np.ndarray:
    square = np.square(np.maximum(hertz, 1e-06))
    curve = (
        12194**2
        * square**2
        / (
            (square + 20.6**2)
            * np.sqrt((square + 107.7**2) * (square + 737.9**2))
            * (square + 12194**2)
        )
    )
    return np.square(curve * 10**0.1) * (hertz < HEARD_UP_TO)


def comb() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    pitches = LOW * 2 ** (
        np.arange(0, 1200 * np.log2(HIGH / LOW) + 1, STEP_CENTS) / 1200
    )
    most = int(UP_TO / LOW)
    number = np.arange(1, most + 1)
    middles = pitches[:, None] * number
    there = middles <= UP_TO
    half = np.minimum(
        np.maximum(LOBE_BINS * BIN, LOBE_PART * middles), pitches[:, None] / 4
    )
    lobes = [
        (
            (middles + shift * pitches[:, None] - half) / BIN + 0.5,
            (middles + shift * pitches[:, None] + half) / BIN + 0.5,
            there * weight,
        )
        for shift, weight in ((0, 1.0), (-0.5, -0.5), (0.5, -0.5))
    ]
    return (pitches, lobes)


PITCHES, LOBES = comb()


def taken(sums: np.ndarray, at: np.ndarray) -> np.ndarray:
    whole = np.clip(at.astype(int), 0, sums.shape[1] - 2)
    part = (at - whole).astype(np.float32)
    return sums[:, whole] * (1 - part) + sums[:, whole + 1] * part


def fine_pitch(power: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    rows, found, weight = (
        np.arange(len(power)),
        np.zeros(len(power)),
        np.zeros(len(power)),
    )
    for number in range(1, FINE_PARTIALS + 1):
        middle = pitch * number / BIN
        around = np.clip(
            np.round(middle).astype(int)[:, None] + np.arange(-2, 3),
            1,
            power.shape[1] - 2,
        )
        peak = around[rows, power[rows[:, None], around].argmax(1)]
        left, top, right = (
            np.log(power[rows, peak + side] + 1e-20) for side in (-1, 0, 1)
        )
        shift = np.clip(
            0.5 * (left - right) / np.minimum(left - 2 * top + right, -1e-06), -0.5, 0.5
        )
        size = (
            np.sqrt(power[rows, peak])
            * number
            * (np.abs(peak + shift - middle) * BIN < 0.03 * pitch * number + BIN)
        )
        found, weight = (found + size * (peak + shift) * BIN / number, weight + size)
    return np.where(weight > 0, found / np.maximum(weight, 1e-20), pitch)


AUDIO_AXES = 2


def followed(wave: np.ndarray) -> dict[str, np.ndarray]:
    if wave.ndim != AUDIO_AXES or not wave.shape[0] or wave.shape[1] < WINDOW:
        raise ValueError("Expected channels by samples covering a full frame")
    hertz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    ear, window = (
        weights_of(hertz).astype(np.float32),
        np.hanning(WINDOW).astype(np.float32),
    )
    begins = np.arange(0, max(wave.shape[1] - WINDOW, 0) + 1, HOP)
    kept = {"level": [], "above": [], "pitch": []}
    for first in range(0, len(begins), AT_ONCE):
        at = begins[first : first + AT_ONCE, None] + np.arange(WINDOW)
        plain = sum(
            np.square(np.abs(np.fft.rfft(side[at] * window))) for side in wave
        ).astype(np.float32)
        power = plain * ear
        sums = np.concatenate(
            [
                np.zeros((len(power), 1), np.float32),
                np.cumsum(power, 1, dtype=np.float64).astype(np.float32),
            ],
            1,
        )
        whole = sums[:, -1]
        line, first_partial = (
            np.zeros((len(power), len(PITCHES)), np.float32) for _ in range(2)
        )
        for begin, end, weight in LOBES:
            inside = np.flatnonzero(weight.any(0))
            each = (
                taken(sums, end[:, inside]) - taken(sums, begin[:, inside])
            ) * weight[:, inside].astype(np.float32)
            line, first_partial = (line + each.sum(2), first_partial + each[:, :, 0])
        line = np.where(
            first_partial
            >= 10 ** (FIRST_DB / 10) * weights_of(PITCHES).astype(np.float32) * line,
            line,
            0,
        )
        best = (
            len(PITCHES)
            - 1
            - (line[:, ::-1] >= AS_GOOD * line.max(1, keepdims=True)).argmax(1)
        )
        held = np.clip(line[np.arange(len(line)), best], 0, None)
        kept["level"].append(10 * np.log10(whole + 1e-12))
        kept["above"].append(
            10
            * np.log10(
                (held + 1e-12) / (np.maximum(whole - held, 0) + 0.001 * whole + 1e-12)
            )
        )
        kept["pitch"].append(fine_pitch(power, PITCHES[best]))
    return {
        name: np.concatenate(parts).astype(np.float32) for name, parts in kept.items()
    }


def runs(
    told: dict[str, np.ndarray], over_db: float, least_s: float
) -> list[tuple[int, int]]:
    sounds = told["level"] > told["level"].max() + SOUNDS_DB
    there = np.flatnonzero(sounds & (told["above"] >= over_db))
    if not len(there):
        return []
    cents = 1200 * np.log2(told["pitch"][there] / LOW)
    cuts = (
        np.flatnonzero(
            (np.diff(there) > BRIDGED + 1)
            | (np.abs(np.diff(cents)) > JUMP_CENTS * np.diff(there))
        )
        + 1
    )
    return [
        (int(part[0]), int(part[-1]) + 1)
        for part in np.split(there, cuts)
        if (part[-1] + 1 - part[0]) * FRAME_S >= least_s
    ]


def moves_in(cents: np.ndarray) -> np.ndarray:
    half = max(1, round(WITHIN_S / FRAME_S / 2))
    padded = np.pad(cents, half, constant_values=np.nan)
    return np.abs(
        cents
        - np.nanmedian(
            np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1
        )
    )
