# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.output import emit

LOWEST_HZ, HIGHEST_HZ, UNDER_FROM_HZ = (80.0, 1300.0, 95.0)
SINGS_UNDER_LOUD_DB, PARTIAL_UNDER_TOP_DB, REST_UNDER_LOUD_DB, REST_LEAST_S = (
    25.0,
    25.0,
    38.0,
    0.25,
)
SHARES, LEAST_MOMENTS = ((0.1, 0.3, 0.5), 50)


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + 1e-16)


def spectra(sound: np.ndarray, size: int, hop: int, bins: int) -> np.ndarray:
    window, count = (
        np.blackman(size).astype(np.float32),
        max(0, 1 + (len(sound) - size) // hop),
    )
    blocks = [
        np.arange(first, min(count, first + 500))[:, None] * hop + np.arange(size)
        for first in range(0, count, 500)
    ]
    return np.concatenate(
        [
            (
                np.abs(np.fft.rfft(sound[block] * window)[:, :bins]) ** 2
                / np.square(window).sum()
            ).astype(np.float32)
            for block in blocks
        ]
    )


def rests_of(sound: np.ndarray, rate: int) -> list[tuple[float, float]]:
    hop = rate // 100
    level = np.square(sound[: len(sound) // hop * hop].reshape(-1, hop)).mean(1)
    dead, smooth = (level < 1e-14, decibels(np.convolve(level, np.ones(5) / 5, "same")))
    if dead.all():
        return []
    quiet = ~dead & (
        smooth < np.percentile(decibels(level[~dead]), 90) - REST_UNDER_LOUD_DB
    )
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0])).reshape(-1, 2)
    return [
        (first / 100, last / 100)
        for first, last in edges
        if (last - first) / 100 >= REST_LEAST_S
    ]


def lowest_partial(moment: np.ndarray, hertz: np.ndarray) -> float | None:
    heard = hertz > LOWEST_HZ
    top, inner = (moment[heard].max(), moment[1:-1])
    peaks = (
        np.flatnonzero(
            (inner > moment[:-2])
            & (inner >= moment[2:])
            & (inner > top * 10 ** (-PARTIAL_UNDER_TOP_DB / 10))
            & heard[1:-1]
        )
        + 1
    )
    if not len(peaks):
        return None
    pitch = hertz[peaks[0]]

    def near(place: float, reach: float) -> float:
        return moment[np.abs(hertz - place) <= reach].max() if place < 1250 else 0.0

    def valley(place: float) -> float:
        away = np.abs(hertz - place)
        return (
            np.median(moment[(away > 0.08 * pitch) & (away < 0.22 * pitch)])
            if place < 1100
            else 1.0
        )

    between, below = (near(1.5 * pitch, 0.06 * pitch), near(0.5 * pitch, 0.06 * pitch))
    voiced = (
        near(2 * pitch, 0.04 * pitch) >= 30 * between
        and between <= 10 * valley(1.5 * pitch)
        and (below <= 10 * valley(0.5 * pitch))
    )
    return float(pitch) if voiced else None


def shares(values: np.ndarray) -> list[float] | None:
    return (
        [round(float(np.nanquantile(values, share)), 1) for share in SHARES]
        if len(values) and (not np.isnan(values).all())
        else None
    )


def asked(recording: np.ndarray, taken: np.ndarray, rate: int) -> dict:
    size, hop = (8192 if rate < 60000 else 16384, rate // 20)
    hertz = np.fft.rfftfreq(size, 1 / rate)
    hertz = hertz[hertz < HIGHEST_HZ]
    sung, noise = (
        spectra(sound, size, hop, len(hertz)) for sound in (recording, taken)
    )
    centre, half, rests = (
        (np.arange(len(sung)) * hop + size / 2) / rate,
        size / 2 / rate,
        rests_of(recording, rate),
    )
    bare = (
        np.any(
            [
                (centre - half >= first + 0.05) & (centre + half <= last - 0.02)
                for first, last in rests
            ],
            0,
        )
        if rests
        else np.zeros(len(sung), bool)
    )
    room = np.median(sung[bare], 0) if bare.sum() >= 3 else np.full(len(hertz), np.nan)
    top = decibels(sung[:, hertz > LOWEST_HZ].max(1))
    told = []
    for moment in np.flatnonzero(top > np.percentile(top, 95) - SINGS_UNDER_LOUD_DB):
        pitch = lowest_partial(sung[moment], hertz)
        under = (
            (hertz > UNDER_FROM_HZ) & (hertz < pitch - max(60, 0.3 * pitch))
            if pitch
            else np.zeros(0, bool)
        )
        if under.sum() >= 5:
            told.append(
                (
                    pitch,
                    top[moment],
                    *(
                        decibels(np.quantile(row[under], 0.3))
                        for row in (sung[moment], noise[moment], room)
                    ),
                )
            )
    if not told:
        return {
            "rest_s": round(sum((last - first for first, last in rests)), 1),
            "under_n": 0,
        }
    pitch, loud, under, took, rest = np.array(told).T
    return {
        "rest_s": round(sum((last - first for first, last in rests)), 1),
        "under_n": len(told),
        "f0": round(float(np.median(pitch)), 1),
        "under_over_taken_db": shares(under - took),
        "under_over_rest_db": shares(under - rest),
        "under_the_voice_db": round(float(np.median(loud - under)), 1),
        "follows_the_voice": (
            round(float(np.polyfit(loud, under, 1)[0]), 2) if len(told) > 30 else None
        ),
        "can_be_read": len(told) >= LEAST_MOMENTS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Were the rests of a voice shut by a gate or an editor? "
            "While somebody sings, no sound of the singer lies "
            "below the lowest partial. What stands there, over the "
            "noise that the cut took and over the bare rests, is "
            "the noise the rests do not show. A quietest tenth of 8 "
            "dB or more over the noise taken means that steady "
            "noise was left; 0 to 3 is a good cut. It says nothing "
            "of hiss over 1 kHz, of a recording cut off in the "
            "lows, of a low bass or of several voices."
        )
    )
    parser.add_argument(
        "cuts",
        type=Path,
        nargs="+",
        help="folders of one voice each, with as-it-was.flac and taken.flac",
    )
    args = parser.parse_args()
    for home in args.cuts:
        recording, rate = sf.read(
            home / "as-it-was.flac", dtype="float32", always_2d=True
        )
        taken = sf.read(home / "taken.flac", dtype="float32", always_2d=True)[0]
        emit(
            json.dumps(
                {
                    "voice": f"{home.parent.name}.{home.name}",
                    **asked(recording.mean(1), taken.mean(1), rate),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
