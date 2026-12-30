from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d

from musetric_toolkit.stem_sources.output import emit

SIZE, HOP, HELD = (4096, 1024, 9)
LOW_HZ, HIGH_HZ = (600.0, 8000.0)
AROUND = 31
LEAST_DB = 10.0
APART_HZ, APART_S = (40.0, 0.5)


def powers(wave: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    hertz = np.fft.rfftfreq(SIZE, 1 / rate)
    band = (hertz > LOW_HZ) & (hertz < HIGH_HZ)
    if len(wave) < SIZE + HELD * HOP:
        return (np.empty((0, band.sum()), np.float32), hertz[band])
    view = np.lib.stride_tricks.sliding_window_view(wave.astype(np.float32), SIZE)[
        ::HOP
    ]
    window = np.hanning(SIZE).astype(np.float32)
    blocks = [
        np.abs(np.fft.rfft(view[start : start + 256] * window, axis=1))[:, band] ** 2
        for start in range(0, len(view), 256)
    ]
    return (np.concatenate(blocks), hertz[band])


def over(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(
        power / (median_filter(power, size=(1, AROUND)) + 1e-20) + 1e-09
    )


def standing(pieces: list[np.ndarray], rate: int) -> np.ndarray | float:
    found = [
        (len(power), over(np.median(power, 0)[None])[0])
        for power in (powers(piece, rate)[0] for piece in pieces)
        if len(power)
    ]
    return (
        np.maximum(
            uniform_filter1d(
                sum((count * line for count, line in found))
                / sum((count for count, _ in found)),
                3,
            ),
            0,
        )
        if found
        else 0.0
    )


def tones(
    wave: np.ndarray,
    rate: int,
    lines: np.ndarray | float = 0.0,
    least: float = LEAST_DB,
) -> list[dict]:
    power, hertz = powers(wave, rate)
    if not len(power):
        return []
    height = (
        over(np.lib.stride_tricks.sliding_window_view(power, HELD, axis=0).mean(-1))
        - lines
    )
    found = []
    for step, line in sorted(
        zip(*np.where(height >= least), strict=False), key=lambda place: -height[place]
    ):
        at, pitch = (step * HOP / rate, hertz[line])
        if not any(
            abs(pitch - other["hertz"]) < APART_HZ and abs(at - other["at"]) < APART_S
            for other in found
        ):
            found.append(
                {
                    "at": round(float(at), 2),
                    "hertz": round(float(pitch)),
                    "over_db": round(float(height[step, line]), 1),
                }
            )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Faint tones that come and go in the pauses of a noise "
            "bank, such as notes from the singer's headphones: a "
            "pitch that stands out of the noise beside it for a "
            "fifth of a second, and does not stand there all the "
            "time as a hum does."
        )
    )
    parser.add_argument(
        "--list", type=Path, required=True, help="a list made by noise_bank.py"
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    args = parser.parse_args()
    tracks: dict[tuple[str, str], list[dict]] = {}
    for row in json.loads(args.list.read_text(encoding="utf-8"))["pieces"]:
        if row["steady"]:
            tracks.setdefault((row["song"], row["track"]), []).append(row)
    for (song, track), rows in tracks.items():
        read = [
            sf.read(args.root / row["piece"], dtype="float32", always_2d=True)
            for row in rows
        ]
        waves, rate = ([wave.mean(1) for wave, _ in read], read[0][1])
        lines = standing(waves, rate)
        heard = [
            (row["from"], found[:4])
            for row, wave in zip(rows, waves, strict=False)
            if (found := tones(wave, rate, lines))
        ]
        emit(
            song,
            track,
            len(rows),
            "pieces,",
            len(heard),
            "with a tone",
            *heard,
            flush=True,
        )


if __name__ == "__main__":
    main()
