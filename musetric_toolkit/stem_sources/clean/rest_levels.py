from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from musetric_toolkit.stem_sources.output import emit

SIZE, HOP = (1024, 441)
OCTAVES = tuple((low, 2 * low) for low in (125, 250, 500, 1000, 2000, 4000, 8000))
SUNG_UNDER_LOUD_DB, REST_UNDER_LOUD_DB, LEAST_PLACES, EVEN_DB = (25, 45, 30, 6)


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(np.asarray(power, np.float64), 0) + 1e-20)


def octave_power(sound: np.ndarray, rate: int) -> np.ndarray:
    hertz, window = (
        np.fft.rfftfreq(SIZE, 1 / rate),
        np.hanning(SIZE).astype(np.float32),
    )
    inside = [(hertz >= low) & (hertz < high) for low, high in OCTAVES]
    places = np.lib.stride_tricks.sliding_window_view(
        np.pad(sound.astype(np.float32), (0, SIZE)), SIZE
    )[::HOP]
    rows = []
    for first in range(0, len(places), 4000):
        power = (
            np.abs(np.fft.rfft(places[first : first + 4000] * window, axis=1)) ** 2
            / np.square(window).sum()
        )
        rows.append(np.stack([power[:, band].mean(1) for band in inside], 1))
    return np.concatenate(rows)


def rests_under_loud(sound: np.ndarray, rate: int) -> dict:
    level = decibels(uniform_filter1d(octave_power(sound.mean(1), rate), 9, axis=0))
    count = min(len(level), len(sound) // HOP)
    level, width = (
        level[:count],
        10 * np.log10(np.array([high - low for low, high in OCTAVES]) / (rate / 2)),
    )
    whole = decibels(
        uniform_filter1d(np.square(sound).mean(1), round(0.1 * rate))[::HOP][:count]
    )
    still = (
        minimum_filter1d(
            uniform_filter1d(np.abs(sound).max(1), round(0.05 * rate))[::HOP][:count], 5
        )
        <= 0
    )
    sung = (
        whole > np.quantile(whole[~still], 0.95) - SUNG_UNDER_LOUD_DB
        if (~still).any()
        else ~still
    )
    if not sung.any():
        return {"rest_s": 0.0}
    loud = float(np.quantile(whole[sung], 0.9))
    rest = ~still & (whole < loud - REST_UNDER_LOUD_DB)
    told = {"loud_db": round(loud, 1), "rest_s": round(rest.sum() * HOP / rate, 1)}
    if rest.sum() < LEAST_PLACES:
        return told
    low = rest & (whole <= np.quantile(whole[rest], 0.5))
    even = np.ptp(level[:, 1:6], axis=1) < EVEN_DB
    return {
        **told,
        "even_share": round(float(even[low].mean()), 2),
        "under_loud_db": [
            round(float(loud - value), 1) for value in np.median(level[low], 0) + width
        ],
        "worst_tenth_under_loud_db": [
            round(float(loud - value), 1)
            for value in np.quantile(level[rest], 0.9, 0) + width
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How far the rests of a recording lie under its loud "
            "singing, octave by octave from 125 Hz. A gate or an "
            "editor makes such a number false, so shut_rests.py is "
            "asked beside it. An even_share near 1 means that the "
            "rests hold only the rounding of the file."
        )
    )
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.files:
        sound, rate = sf.read(path, always_2d=True)
        emit(
            json.dumps(
                {
                    "voice": f"{path.parent.name}.{path.stem}",
                    "file": path.as_posix(),
                    **rests_under_loud(sound, rate),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
