# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.output import emit

FRAME, RATES, NEAR_NOTHING, BESIDE = (1024, (44100, 48000), 0.03, 8)
FROM_HZ, TO_HZ, READ_S, LOUD_SHARE = (1000.0, 12000.0, 1.2, 0.6)
SURE_SIGMAS, SURE_SHARE = (12.0, 1.5)
WALL_STEP_HZ, WALL_FALL_DB, WALL_FROM_HZ, WALL_FRAME = (500.0, 25.0, 12000.0, 4096)


def by_sine(size: int) -> np.ndarray:
    return np.sin(np.pi * (np.arange(size) + 0.5) / size)


def by_kaiser(size: int, bend: float = 4.0) -> np.ndarray:
    grown = np.cumsum(np.kaiser(size // 2 + 1, np.pi * bend))
    return np.sqrt(np.concatenate([grown[:-1], grown[:-1][::-1]]) / grown[-1])


SHAPES = {"sine": by_sine(2 * FRAME), "kaiser": by_kaiser(2 * FRAME)}


def coefficients(wave: np.ndarray, shape: np.ndarray, offset: int) -> np.ndarray:
    size = len(shape) // 2
    count = (len(wave) - offset) // size - 1
    frames = (
        np.lib.stride_tricks.sliding_window_view(wave[offset:], 2 * size)[::size][
            :count
        ]
        * shape
    )
    turned = np.fft.fft(
        frames * np.exp(-1j * np.pi * np.arange(2 * size) / (2 * size)), axis=1
    )[:, :size]
    return (
        np.sqrt(2 / size)
        * (
            turned
            * np.exp(-1j * np.pi / size * (np.arange(size) + 0.5) * (size / 2 + 0.5))
        ).real
    )


def at_rate(wave: np.ndarray, rate: int, wanted: int) -> np.ndarray:
    if rate == wanted:
        return wave
    whole = wave[: len(wave) // rate * rate] if len(wave) >= rate else wave
    size = round(len(whole) * wanted / rate)
    found, moved = (np.fft.rfft(whole), np.zeros(size // 2 + 1, complex))
    both = min(len(found), len(moved))
    moved[:both] = found[:both]
    return np.fft.irfft(moved, size) * size / len(whole)


def near_nothing(wave: np.ndarray, rate: int, shape: np.ndarray, offset: int) -> float:
    size = len(shape) // 2
    hertz = (np.arange(size) + 0.5) * rate / 2 / size
    found = np.abs(coefficients(wave, shape, offset))[
        :, (hertz > FROM_HZ) & (hertz < TO_HZ)
    ]
    loud = np.square(found).mean(1)
    found = found[loud > np.quantile(loud, 1 - LOUD_SHARE)]
    around = np.lib.stride_tricks.sliding_window_view(
        np.pad(found, ((0, 0), (BESIDE, BESIDE)), mode="edge"), 2 * BESIDE + 1, axis=1
    )
    return float(
        (found < NEAR_NOTHING * np.sqrt(np.square(around).mean(2)) + 1e-09).mean()
    )


def loudest_place(wave: np.ndarray, rate: int, seconds: float) -> np.ndarray:
    size = round(seconds * rate)
    if len(wave) <= size:
        return wave
    grown = np.concatenate([[0.0], np.cumsum(np.square(wave))])
    starts = np.arange(0, len(wave) - size, rate // 4)
    return wave[starts[(grown[starts + size] - grown[starts]).argmax()] :][:size]


def grid_of(wave: np.ndarray, rate: int) -> dict:
    place, best = (loudest_place(wave, rate, 2.0), {})
    for wanted in RATES:
        read = at_rate(place, rate, wanted)[: round(READ_S * wanted)]
        for name, shape in SHAPES.items():
            shares = np.array(
                [near_nothing(read, wanted, shape, offset) for offset in range(FRAME)]
            )
            top = int(shares.argmax())
            others = np.delete(shares, np.arange(top - 2, top + 3) % FRAME)
            stands = float((shares[top] - others.mean()) / max(others.std(), 1e-09))
            if stands > best.get("sigmas", -1.0):
                best = {
                    "rate": wanted,
                    "shape": name,
                    "offset": top,
                    "share": round(float(shares[top]), 3),
                    "others": round(float(np.median(others)), 3),
                    "sigmas": round(stands, 1),
                }
    return {
        "coded": best["sigmas"] >= SURE_SIGMAS
        and best["share"] >= SURE_SHARE * best["others"],
        **best,
    }


def wall_of(wave: np.ndarray, rate: int) -> float | None:
    count = len(wave) // WALL_FRAME
    power = np.square(
        np.abs(
            np.fft.rfft(
                wave[: count * WALL_FRAME].reshape(count, WALL_FRAME)
                * np.hanning(WALL_FRAME),
                axis=1,
            )
        )
    )
    power = power[power.sum(1) >= np.quantile(power.sum(1), 0.5)].mean(0)
    hertz = np.arange(len(power)) * rate / WALL_FRAME
    edges = np.arange(WALL_FROM_HZ, rate / 2 - 2 * WALL_STEP_HZ, WALL_STEP_HZ)

    def level(low):
        return 10 * np.log10(
            power[(hertz >= low) & (hertz < low + WALL_STEP_HZ)].mean() + 1e-20
        )

    falls = [level(edge - WALL_STEP_HZ) - level(edge + WALL_STEP_HZ) for edge in edges]
    return (
        float(edges[int(np.argmax(falls))])
        if falls and max(falls) >= WALL_FALL_DB
        else None
    )


def main() -> None:
    import soundfile

    parser = argparse.ArgumentParser(
        description=(
            "Tell whether a recording once went through a lossy "
            "coder of the AAC kind: read in the coder's own frames, "
            "at the one right offset, many coefficients are almost "
            "nothing. A wall in the highs is only a suspicion. "
            "Nothing leaves a list because of it."
        )
    )
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--out", type=Path, help="one line of JSON for each file is added here"
    )
    args = parser.parse_args()
    for path in args.files:
        wave, rate = soundfile.read(path, always_2d=True)
        told = {
            "file": path.as_posix(),
            **grid_of(wave[:, 0], rate),
            "wall_hz": wall_of(wave[:, 0], rate),
        }
        emit(json.dumps(told, ensure_ascii=False), flush=True)
        if args.out:
            with args.out.open("a", encoding="utf-8", newline="\n") as out:
                out.write(json.dumps(told, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
