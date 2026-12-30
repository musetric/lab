from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, median_filter

from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.rounds.fixed_tones import (
    DATA,
    LIVE_DB,
    LOUD_S,
    LOUD_SHARE,
    bands,
    decibels,
)

if __name__ == "__main__":
    give_way()
WINDOW_S, FROM_HZ, TO_HZ = (1.5, 30.0, 16000.0)
RIDGE_HZ, BESIDE_HZ, OVER_DB, THERE_SHARE, NEXT_HZ = (1.0, 9.0, 9.0, 0.6, 4.0)
MIDDLE = (0.1, 0.9)


def seen_of(wave: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    size = round(WINDOW_S * rate / 1024) * 1024
    window, bins = (
        np.hanning(size + 1)[:-1].astype(np.float32),
        int(min(TO_HZ, rate / 2 - 50) * size / rate),
    )
    rows = []
    for at in range(0, len(wave) - size + 1, size // 2):
        frame = wave[at : at + size]
        if decibels((frame.reshape(8, -1) ** 2).mean(1)).min() > LIVE_DB:
            rows.append(
                decibels(
                    (
                        np.abs(np.fft.rfft(frame * window[:, None], axis=0)[:bins]) ** 2
                    ).mean(1)
                    * 2
                    / window.sum() ** 2
                )
            )
    return (np.array(rows, np.float32), rate / size)


def drifting(level: np.ndarray, step: float) -> list[dict]:
    around, near = (2 * round(BESIDE_HZ / step) + 1, 2 * round(RIDGE_HZ / step) + 1)
    beside = median_filter(level, (1, around))
    over = maximum_filter1d(level, near, axis=1) - beside
    share = (over >= OVER_DB).mean(0)
    hertz = np.arange(len(share)) * step
    apart = 2 * round(NEXT_HZ / 2 / step) + 1
    score = share + np.median(over, 0) * 0.001
    found: list[dict] = []
    for at in np.flatnonzero(
        (score >= maximum_filter1d(score, apart))
        & (share >= THERE_SHARE)
        & (hertz >= FROM_HZ)
    ):
        if found and hertz[at] - found[-1]["at"] < NEXT_HZ / 2:
            continue
        low = max(0, at - near)
        ridge = level[:, low : at + near + 1]
        there = over[:, at] >= OVER_DB
        where = hertz[low + ridge.argmax(1)][there]
        height = ridge.max(1)[there]
        parts = np.array_split(np.arange(len(level)), 5)
        found.append(
            {
                "at": round(float(hertz[at]), 2),
                "hz": round(float(np.median(where)), 2),
                "from_hz": round(float(np.quantile(where, MIDDLE[0])), 2),
                "to_hz": round(float(np.quantile(where, MIDDLE[1])), 2),
                "db": round(float(np.median(height)), 1),
                "over_beside_db": round(float(np.median(over[there, at])), 1),
                "there": round(float(there.mean()), 2),
                "level_moves_db": round(
                    float(np.quantile(height, 0.9) - np.quantile(height, 0.1)), 1
                ),
                "there_by_fifths": [
                    round(float(there[part].mean()), 2) for part in parts
                ],
            }
        )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Find tones that are there nearly all the time and "
            "drift by up to 1 Hz, as a motor does: fixed_tones.py "
            "looks for one frequency held to a tenth of a hertz and "
            "misses them."
        )
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1))
    args = parser.parse_args()
    done = (
        {
            json.loads(line)["name"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
        }
        if args.out.exists()
        else set()
    )
    with args.out.open("a", encoding="utf-8") as out:
        for band in bands()[args.part[0] :: args.part[1]]:
            if band["name"] in done:
                continue
            wave, rate = sf.read(DATA / band["file"], dtype="float32", always_2d=True)
            short = round(LOUD_S * rate)
            whole = decibels(
                (
                    wave[: len(wave) // short * short].reshape(-1, short, wave.shape[1])
                    ** 2
                ).mean((1, 2))
            )
            loud = float(np.quantile(whole[whole > LIVE_DB], LOUD_SHARE))
            level, step = seen_of(wave, rate)
            lines = [
                {**line, "under_loud_db": round(line["db"] - loud, 1)}
                for line in drifting(level, step)
            ]
            out.write(
                json.dumps(
                    {
                        "name": band["name"],
                        "windows": len(level),
                        "loud_db": round(loud, 1),
                        "lines": lines,
                    }
                )
                + "\n"
            )
            out.flush()


if __name__ == "__main__":
    main()
