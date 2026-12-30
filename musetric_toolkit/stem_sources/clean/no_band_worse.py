# ruff: noqa: PLC0415, PLR0913, PLR2004
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

ROOT = STEM_PROJECT
SIZE, HOP, OCTAVE = (16384, 2048, 1 / 3)
FIRST_HZ, LAST_HZ, UNDER_VOICE_HZ = (20.0, 16000.0, 70.0)
WORSE_DB, HEARD_DB, TAKEN_AT_MOST = (1.0, -10.0, 1.0)
PUT_IN_TIMES, PUT_IN_AT_MOST_DB = (2.0, -60.0)


def powers(audio: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, ((SIZE // 2, SIZE // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE, axis=0)[::HOP]
    return sum(
        np.square(np.abs(np.fft.rfft(frames[:, channel] * np.hanning(SIZE), axis=1)))
        for channel in range(audio.shape[1])
    )


def db(value: float) -> float:
    return 10 * np.log10(max(value, 1e-30))


def bands_of(rate: int) -> list[tuple[float, float]]:
    count = int(np.log2(min(LAST_HZ, rate / 2) / FIRST_HZ) / OCTAVE)
    return [
        (FIRST_HZ * 2 ** (step * OCTAVE), FIRST_HZ * 2 ** ((step + 1) * OCTAVE))
        for step in range(count)
    ]


def noise_left(
    recording: np.ndarray,
    taken: np.ndarray,
    noise: np.ndarray,
    moments: np.ndarray,
    rate: int,
    in_rests: bool,
) -> dict[float, float]:
    cleaned, cut, hertz, told = (
        powers(recording - taken),
        powers(taken),
        np.arange(SIZE // 2 + 1) * rate / SIZE,
        {},
    )
    chosen = (
        np.interp(
            np.arange(len(cut)) * HOP,
            np.arange(len(moments)) * len(recording) / len(moments),
            moments.astype(float),
        )
        > 0.99
    )
    for low, high in bands_of(rate):
        cells = (hertz >= low) & (hertz < high)
        usual = noise[cells].sum()
        if in_rests or high <= UNDER_VOICE_HZ:
            told[round(low, 1)] = db(cleaned[chosen][:, cells].sum(1).mean() / usual)
        else:
            missing = (
                1
                - np.minimum(cut[chosen][:, cells].sum(1) / usual, TAKEN_AT_MOST).mean()
            )
            told[round(low, 1)] = db(missing)
    return told


def put_in_db(recording: np.ndarray, taken: np.ndarray) -> float:
    def near(power):
        return (power[:, :-2] + power[:, 1:-1] + power[:, 2:]) / 3

    before, after = (near(powers(recording)), near(powers(recording - taken)))
    return db(
        ((after - before) * (after > PUT_IN_TIMES * before)).sum()
        / len(before)
        / np.quantile(before.sum(1), 0.95)
    )


def bands_worse(
    recording: np.ndarray,
    before: np.ndarray,
    now: np.ndarray,
    sung: np.ndarray,
    rests: np.ndarray,
    rate: int,
) -> list[dict]:
    power, worse = (powers(recording), [])
    quiet = (
        np.interp(
            np.arange(len(power)) * HOP,
            np.arange(len(rests)) * len(recording) / len(rests),
            rests.astype(float),
        )
        > 0.99
    )
    noise = power[quiet].mean(0)
    for name, moments in (("singing", sung), ("rests", rests)):
        old, new = (
            noise_left(recording, taken, noise, moments, rate, name == "rests")
            for taken in (before, now)
        )
        worse += [
            {
                "where": name,
                "from_hz": low,
                "before_db": round(old[low], 1),
                "now_db": round(new[low], 1),
            }
            for low in old
            if new[low] > max(old[low] + WORSE_DB, HEARD_DB)
        ]
    return worse


def main() -> None:
    import soundfile as sf

    import musetric_toolkit.denoise_audio.noise_floor as nf
    import musetric_toolkit.denoise_audio.steady_cut as sc
    from musetric_toolkit.denoise_audio import rest_floor
    from musetric_toolkit.denoise_audio.tensors import tensor

    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("now", type=Path)
    given = parser.parse_args()
    (recording, rate), before, now = (
        sf.read(given.recording, always_2d=True),
        sf.read(given.before, always_2d=True)[0],
        sf.read(given.now, always_2d=True)[0],
    )
    power = nf.power_of(recording)
    floors, known = rest_floor.noise_in_the_rests(
        power, *nf.floor_of(recording, rate), rate
    )
    rests = sc.at_rest(
        sc.over_the_floor(
            tensor(power),
            tensor(floors),
            sc.second_of_frames(len(power), rate, len(known)),
            rate,
        )
    )
    worse = bands_worse(recording, before, now, rests < 0.1, rests > 0.9, rate)
    put_in = round(float(put_in_db(recording, now)), 1)
    emit(json.dumps({"worse": worse, "put_in_db": put_in}))
    sys.exit(int(bool(worse) or bool(put_in > PUT_IN_AT_MOST_DB)))


if __name__ == "__main__":
    main()
