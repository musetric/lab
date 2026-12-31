import subprocess
from pathlib import Path

import numpy as np

RATE = 32000
STEP = RATE // 20
FRAME = 1024
HOP = 256
BEFORE = int(0.03 * RATE)
AFTER = int(0.06 * RATE)
LIMIT_DB = -45.0
OPEN_SECONDS = 2.0
LONG_PAUSE = 0.8
BAND_SOUNDS_DB = 20.0
MOVED_TO_FIND = range(5, 140, 9)
MOVED_TO_WEIGH = range(7, 60, 5)
FREQUENCIES = np.arange(FRAME // 2 + 1) * RATE / FRAME
LOW_HZ = 150
HIGH_HZ = 12000
CORRELATION_HIGH_HZ = 9000
FLOOR_DB = -70
MIN_PAUSE_STEPS = 8
MIN_MARGIN = 2
HEARD = (FREQUENCIES > LOW_HZ) & (FREQUENCIES < HIGH_HZ)
WINDOW = np.hanning(FRAME)

Pause = tuple[float, float]


def decibels(power: np.ndarray | float) -> np.ndarray | float:
    return 10 * np.log10(power + 1e-15)


def read(ffmpeg: str, path: Path) -> np.ndarray:
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-af",
        "highpass=f=80",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-",
    ]
    decoded = subprocess.run(command, capture_output=True, check=True)  # noqa: S603
    return np.frombuffer(decoded.stdout, np.float32).astype(np.float64)


def levels(sound: np.ndarray) -> np.ndarray:
    return decibels(
        (sound[: len(sound) // STEP * STEP].reshape(-1, STEP) ** 2).mean(axis=1)
    )


def open_pauses(voice: np.ndarray) -> list[Pause]:
    level = levels(voice)
    audible = level[level > FLOOR_DB]
    if not audible.size:
        return []
    loud = np.percentile(audible, 90)
    quiet = np.concatenate(
        [[False], (level < loud - 15) & (level > loud - 55), [False]]
    )
    edges = np.flatnonzero(np.diff(quiet.astype(int)))
    return [
        (start * 0.05 + 0.05, end * 0.05 - 0.05)
        for start, end in edges.reshape(-1, 2)
        if end - start >= MIN_PAUSE_STEPS
    ]


def fit(
    voice: np.ndarray, band: np.ndarray, pauses: list[Pause], moved: float
) -> np.ndarray:
    total = np.zeros(BEFORE + AFTER)
    other = np.roll(band, int(moved * RATE))
    for start, end in pauses:
        first, last = int(start * RATE), int(end * RATE)
        size = 2 ** int(np.ceil(np.log2((last - first) * 2 + RATE // 5)))
        window = np.hanning(last - first)
        cross = np.fft.rfft(voice[first:last] * window, size) * np.conj(
            np.fft.rfft(other[first:last] * window, size)
        )
        cross /= np.abs(cross) + 1e-12
        frequency = np.arange(len(cross)) * RATE / size
        cross[(frequency < LOW_HZ) | (frequency > CORRELATION_HIGH_HZ)] = 0
        lags = np.fft.irfft(cross, size)
        total += np.concatenate([lags[-BEFORE:], lags[:AFTER]]) * size**0.5
    return np.abs(total) / len(pauses) ** 0.5


def spectra(sound: np.ndarray, pauses: list[Pause], delay: int) -> np.ndarray:
    rows = []
    for start, end in pauses:
        for first in range(int(start * RATE), int(end * RATE) - FRAME + 1, HOP):
            at = first - delay
            inside = at >= 0 and at + FRAME <= len(sound)
            rows.append(
                np.fft.rfft(WINDOW * sound[at : at + FRAME])[HEARD]
                if inside
                else np.zeros(int(HEARD.sum()), complex)
            )
    return np.array(rows)


def carried(voice: np.ndarray, band: np.ndarray) -> float:
    power = np.abs(voice) ** 2
    weight = 1 / (power + np.median(power, axis=0) + 1e-15)
    gain = (weight * voice * np.conj(band)).sum(axis=0) / (
        (weight * np.abs(band) ** 2).sum(axis=0) + 1e-20
    )
    return float((np.abs(gain) ** 2 * (np.abs(band) ** 2).mean(axis=0)).sum())


def leak(
    voice: np.ndarray, band: np.ndarray, pauses: list[Pause], delay: int
) -> tuple[float, float]:
    heard, own = spectra(voice, pauses, 0), spectra(band, pauses, delay)
    by_chance = [
        carried(heard, spectra(band, pauses, delay + moved * RATE))
        for moved in MOVED_TO_WEIGH
    ]
    found = carried(heard, own)
    whole = float((np.abs(own) ** 2).mean(axis=0).sum())
    return float(
        decibels(max(found - float(np.mean(by_chance)), 1e-14) / (whole + 1e-15))
    ), found / (max(by_chance) + 1e-15)


def verdict(found: bool, loudest: float, seconds: float) -> str:
    if seconds < OPEN_SECONDS:
        return "cannot tell"
    return "fails" if found and loudest > LIMIT_DB else "passes"


def of_voice(voice: np.ndarray, band: np.ndarray) -> dict:
    pauses = open_pauses(voice)
    seconds = sum(end - start for start, end in pauses)
    if seconds < OPEN_SECONDS:
        return {
            "verdict": verdict(False, 0, seconds),
            "pause_seconds": round(seconds, 1),
        }
    lags = fit(voice, band, pauses, 0)
    delay = int(lags.argmax()) - BEFORE
    best_moved = max(
        float(fit(voice, band, pauses, moved).max()) for moved in MOVED_TO_FIND
    )
    found = float(lags.max()) > best_moved
    over_all, _ = leak(voice, band, pauses, delay)
    loudest, at = over_all, None
    level = levels(band)
    sounds = np.percentile(level, 90) - BAND_SOUNDS_DB
    for start, end in pauses:
        if (
            end - start >= LONG_PAUSE
            and level[int(start * 20) : int(end * 20)].mean() > sounds
        ):
            here, over_chance = leak(voice, band, [(start, end)], delay)
            if over_chance > MIN_MARGIN and here > loudest:
                loudest, at = here, round(start, 1)
    return {
        "verdict": verdict(found, loudest, seconds),
        "pause_seconds": round(seconds, 1),
        "fit": round(float(lags.max()), 1),
        "best_moved": round(best_moved, 1),
        "delay_ms": round(delay / RATE * 1000, 1),
        "all_pauses_db": round(over_all, 1),
        "loudest_db": round(loudest, 1),
        "loudest_at": at,
    }
