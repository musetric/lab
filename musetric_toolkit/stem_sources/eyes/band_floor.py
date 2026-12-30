# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, stft
from scipy.stats import gamma

from musetric_toolkit.stem_sources.eyes import clean_tracks, pauses
from musetric_toolkit.stem_sources.locations import STEM_PROJECT

HERE = STEM_PROJECT / "tools" / "eyes"
RATE, FRAME = (clean_tracks.RATE, clean_tracks.RATE // 100)
BLACK, OPEN_DB, CALM_DB, LONG = (1e-14, -95.0, -30.0, 100)
SWAY_DB, SLOPE_DB, WITHIN_DB, LEAST_S = (3.5, 1.5, 3.0, 1.5)
TONE_HZ, TONE_SHARE, NEAR_S = (300, 0.25, 1.5)
SIZE, HOP, TOGETHER, LOWEST, SPREAD = (4096, 2048, 6, 0.03, 0.8)
SOUNDS_DB = -30.0
RANGES = {
    "under 300 Hz": (40, 300),
    "300 to 4000 Hz": (300, 4000),
    "4 to 16 kHz": (4000, 16000),
    "over 16 kHz": (16000, 22051),
}


def told(power: float) -> float:
    return round(float(10 * np.log10(power + BLACK)), 1)


def spectrum(wave: np.ndarray, loud: float) -> tuple[np.ndarray, np.ndarray]:
    hertz, _, lines = stft(
        wave, RATE, "hann", SIZE, SIZE - HOP, boundary=None, padded=False
    )
    window = np.hanning(SIZE)
    power = (
        np.abs(lines) ** 2 * window.sum() ** 2 / (SIZE * np.square(window).sum()) / loud
    )
    power[1:-1] *= 2
    return (hertz, power)


def steady(level: np.ndarray, power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sums = np.concatenate([[0], np.cumsum(power)])

    def mean(first, last):
        return (
            sums[last : len(sums) - LONG + last]
            - sums[first : len(sums) - LONG + first]
        ) / (last - first) + BLACK

    whole, early, late = (mean(0, LONG), mean(0, LONG // 2), mean(LONG // 2, LONG))
    squares, plain = (
        np.concatenate([[0], np.cumsum(level**exponent)]) for exponent in (2, 1)
    )
    sway = np.sqrt(
        np.maximum(
            0,
            (squares[LONG:] - squares[:-LONG]) / LONG
            - np.square((plain[LONG:] - plain[:-LONG]) / LONG),
        )
    )
    lowest = np.lib.stride_tricks.sliding_window_view(level, LONG).min(1)
    calm = 10 * np.log10(whole)
    return (
        (lowest > OPEN_DB)
        & (calm < CALM_DB)
        & (sway < SWAY_DB)
        & (np.abs(10 * np.log10(early / late)) < SLOPE_DB),
        calm,
    )


def bound(hertz: np.ndarray, power: np.ndarray, level: np.ndarray) -> float | None:
    count = min(power.shape[1], len(level) * FRAME // HOP - 2)
    heard = np.array(
        [
            level[at * HOP // FRAME : (at * HOP + SIZE) // FRAME].min()
            for at in range(count)
        ]
    )
    if count < TOGETHER + 20:
        return None
    awake = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(heard, TOGETHER).min(1) > OPEN_DB
    )
    if len(awake) < 20:
        return None
    sums = np.concatenate(
        [np.zeros((len(power), 1)), np.cumsum(power[:, :count], 1)], 1
    )
    lowest = np.quantile(
        (sums[:, awake + TOGETHER] - sums[:, awake]) / TOGETHER, LOWEST, axis=1
    ) / (gamma.ppf(LOWEST, TOGETHER * SPREAD) / (TOGETHER * SPREAD))
    return told(lowest[hertz > RANGES["under 300 Hz"][0]].sum())


def group(
    calm: np.ndarray, at: np.ndarray, middle: float, size: int
) -> tuple[np.ndarray, np.ndarray]:
    inside = at[np.abs(calm[at] - middle) < WITHIN_DB]
    covered = np.zeros(size, bool)
    for first in inside:
        covered[first : first + LONG] = True
    return (inside, covered)


def told_of(
    calm: np.ndarray,
    inside: np.ndarray,
    covered: np.ndarray,
    hertz: np.ndarray,
    lines: np.ndarray,
) -> dict:
    here = covered[
        np.minimum(
            (np.arange(lines.shape[1]) * HOP + SIZE // 2) // FRAME, len(covered) - 1
        )
    ]
    middle = lines[:, here].mean(1)
    heard = np.where(hertz > RANGES["under 300 Hz"][0], middle, 0)
    strongest = int(np.argmax(heard))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], covered.astype(int), [0]])))
    places = sorted(
        zip(edges[::2] / 100, edges[1::2] / 100, strict=False),
        key=lambda place: place[0] - place[1],
    )
    return {
        "db": round(float(np.median(calm[inside])), 1),
        "s": round(float(covered.sum()) / 100, 1),
        "ranges_db": {
            name: told(middle[(hertz >= low) & (hertz < up)].sum())
            for name, (low, up) in RANGES.items()
        },
        "strongest_hz": round(float(hertz[strongest])),
        "strongest_share": round(
            float(heard[max(0, strongest - 2) : strongest + 3].sum() / heard.sum()), 2
        ),
        "times": len(places),
        "places": [
            [round(float(start), 1), round(float(end), 1)] for start, end in places[:3]
        ],
    }


def of_file(file: str) -> dict:
    pauses.idle()
    wave = clean_tracks.one_channel(file).astype("float64")
    loud = pauses.noise.loudness(wave)
    row = {"file": file, "seconds": round(len(wave) / RATE, 1)}
    if not loud:
        return {**row, "loud_dbfs": None, "sounds_s": 0.0}
    high = sosfilt(butter(4, 40, "highpass", fs=RATE, output="sos"), wave)
    size = len(wave) // FRAME
    power = np.square(high[: size * FRAME].reshape(size, FRAME)).mean(1) / loud
    level = 10 * np.log10(power + BLACK)
    plays = level > SOUNDS_DB
    row |= {
        "loud_dbfs": told(loud),
        "mean_dbfs": told(np.square(wave).mean()),
        "sounds_s": round(float(plays.sum()) / 100, 1),
        "closed_s": round(float((level < OPEN_DB).sum()) / 100, 1),
    }
    hertz, lines = spectrum(high, loud)
    near = np.convolve(plays, np.ones(round(2 * NEAR_S * 100) + 1), "same") > 0
    row["lowest_db"] = bound(hertz, lines, np.where(near, level, -140.0))
    found, calm = steady(level, power)
    above = lines[hertz > TONE_HZ]
    tone = np.convolve(above.max(0), [1.0], "same") / (
        lines[hertz > RANGES["under 300 Hz"][0]].sum(0) + BLACK
    )
    frames = np.minimum(np.arange(len(calm)) * FRAME // HOP + 1, len(tone) - 1)
    at = np.flatnonzero(found & (tone[frames] < TONE_SHARE))
    if not len(at):
        return row
    counts = np.convolve(
        np.histogram(calm[at], np.arange(-100, CALM_DB + 1))[0], np.ones(5), "same"
    )
    common = group(calm, at, -99.5 + int(np.argmax(counts)), size)
    if common[1].sum() / 100 >= LEAST_S:
        row["most_often"] = told_of(calm, *common, hertz, lines)
    for step in range(len(counts) - 1, -1, -1):
        if counts[step] < 25:
            continue
        loudest = group(calm, at, -99.5 + step, size)
        if loudest[1].sum() / 100 >= LEAST_S:
            row["loudest"] = told_of(calm, *loudest, hertz, lines)
            break
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The noise of each recording of instruments: the steady "
            "noise in its open rests, and the lowest level each "
            "pitch falls to while it sounds."
        )
    )
    parser.add_argument(
        "files", type=Path, help="one path a line, from the data folder"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    known = (
        {
            json.loads(line)["file"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    files = [
        file
        for file in dict.fromkeys(args.files.read_text(encoding="utf-8").splitlines())
        if file and file not in known
    ]
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        for row in pool.map(of_file, files):
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
