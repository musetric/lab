from __future__ import annotations

import numpy as np

from musetric_toolkit.stem_sources.rounds.music_in_pauses import (
    HIGH_HZ,
    HOP,
    LOW_HZ,
    SIZE,
    UNDER_VOICE_DB,
    pieces,
)
from musetric_toolkit.stem_training.song_unet import RATE

PLAYS, LOUD, EDGE = (0.001, 90, RATE // 100)

SILENT, SOUNDING, BY_HEART = (-120, -60, 0.4)

WINDOW = np.hanning(SIZE)

HEARD = (np.fft.rfftfreq(SIZE, 1 / RATE) > LOW_HZ) & (
    np.fft.rfftfreq(SIZE, 1 / RATE) < HIGH_HZ
)


def level(wave: np.ndarray) -> np.ndarray:
    return np.sqrt((wave**2).mean(-1))


def in_decibels(power: float) -> float:
    return round(float(10 * np.log10(max(power, 1e-30))), 1)


def pauses(voice: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, float]:
    if voice.ndim != 1 or voice.shape != band.shape or voice.size < SIZE:
        raise ValueError("Expected aligned mono audio covering a full window")
    sung, played = (
        pieces(np.ascontiguousarray(voice)),
        pieces(np.ascontiguousarray(band)),
    )
    whole = level(sung)
    loud = (
        float(np.percentile(whole[whole > PLAYS], LOUD))
        if (whole > PLAYS).any()
        else 0.0
    )
    return (
        (
            level(sung.reshape(len(sung), 8, -1)).max(1)
            < loud * 10 ** (-UNDER_VOICE_DB / 20)
        )
        & (level(played) > PLAYS),
        loud,
    )


def amid(rest: np.ndarray) -> np.ndarray:
    beside = np.concatenate([[False], rest, [False]])
    return rest & beside[:-2] & beside[2:]


def muted(length: int, rest: np.ndarray) -> np.ndarray:
    steps = np.zeros(length + 1)
    for begin in np.flatnonzero(rest) * HOP:
        steps[max(0, begin - EDGE)] += 1
        steps[min(length, begin + SIZE + EDGE)] -= 1
    sung = (np.cumsum(steps[:-1]) < 1).astype(float)
    whole = np.cumsum(np.concatenate([[0.0], np.pad(sung, EDGE, "edge")]))
    return (whole[2 * EDGE + 1 :] - whole[: -2 * EDGE - 1]) / (2 * EDGE + 1)


def spectra(wave: np.ndarray, rest: np.ndarray) -> np.ndarray:
    return (
        np.fft.rfft(pieces(np.ascontiguousarray(wave))[rest] * WINDOW)[:, HEARD]
        * (2 / SIZE / (WINDOW**2).sum()) ** 0.5
    )


def of_the_band(sound: np.ndarray, band: np.ndarray) -> float:
    own, other, count = (
        (np.abs(sound) ** 2).sum(0),
        (np.abs(band) ** 2).sum(0),
        len(sound),
    )
    same = np.clip(
        (
            np.abs((sound * band.conj()).sum(0)) ** 2 / np.maximum(own * other, 1e-30)
            - 1 / count
        )
        / (1 - 1 / count),
        0,
        None,
    )
    return float((same * own).sum() / count)


MIN_RESTS = 2


def told_of(found: np.ndarray, band: np.ndarray, rest: np.ndarray, loud: float) -> dict:
    if loud <= 0 or rest.sum() < MIN_RESTS:
        raise ValueError("Expected an active voice and two or more rest windows")
    there, played = (spectra(wave, rest) for wave in (found, band))
    moments = (np.abs(there) ** 2).sum(1) / loud**2
    return {
        "pauses": int(rest.sum()),
        "left": in_decibels(float(np.median(moments))),
        "worst": in_decibels(float(np.percentile(moments, LOUD))),
        "music": in_decibels(of_the_band(there, played) / loud**2),
        "band": in_decibels(float(np.median((np.abs(played) ** 2).sum(1))) / loud**2),
    }


def by_heart(rows: dict[str, dict]) -> tuple[float, float, float]:
    own, left = (
        np.array([row[what] for row in rows.values()]) for what in ("own", "left")
    )
    heard, loud, silent = (own > SILENT, left[own >= SOUNDING], left[own <= SILENT])
    if (
        min(len(loud), len(silent)) < MIN_RESTS
        or not np.ptp(own[heard])
        or not np.ptp(left[heard])
    ):
        raise ValueError("Need variable levels and at least two examples per group")
    error = (loud.var(ddof=1) / len(loud) + silent.var(ddof=1) / len(silent)) ** 0.5
    return (
        float(np.corrcoef(own[heard], left[heard])[0, 1]),
        float(loud.mean() - silent.mean()),
        float(error),
    )
