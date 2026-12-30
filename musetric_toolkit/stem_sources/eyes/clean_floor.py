# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from musetric_toolkit.stem_sources.eyes import pauses
from musetric_toolkit.stem_sources.eyes.pauses import RATE
from musetric_toolkit.stem_sources.locations import FFMPEG, STEM_PROJECT

HERE = STEM_PROJECT / "tools" / "eyes"
SIZE, HOP = (4096, 2048)
HERTZ = np.fft.rfftfreq(SIZE, 1 / RATE)
RANGES = ((40, 100), (100, 400), (400, 2000), (2000, 8000), (8000, 16000))
SHARE = 0.05
OVER = -1 / np.log(1 - SHARE)
SOUNDS_DB, SILENT, WINDOW_S, STEP_S, LEAST_FRAMES = (30.0, 1e-13, 20.0, 5.0, 60)
SOFT_S, SHOWN_S = (0.3, 3.0)


def powers(wave: np.ndarray) -> np.ndarray:
    count = max(1, 1 + (len(wave) - SIZE) // HOP)
    wave = np.pad(wave, (0, max(0, SIZE - len(wave))))
    shape = (np.hanning(SIZE) * np.sqrt(8 / 3)).astype("float32")
    frames = np.lib.stride_tricks.sliding_window_view(wave, SIZE)[::HOP][:count]
    out = np.empty((count, len(HERTZ)), "float32")
    for start in range(0, count, 512):
        out[start : start + 512] = (
            np.abs(np.fft.rfft(frames[start : start + 512] * shape)) ** 2
        )
    return out * 2 / SIZE**2


def most_noise(power: np.ndarray) -> np.ndarray:
    return np.quantile(power, SHARE, axis=0) * OVER


def in_ranges(line: np.ndarray, loud: float) -> list[float]:
    return [
        round(
            float(
                10
                * np.log10(line[(low <= HERTZ) & (high > HERTZ)].sum() / loud + 1e-14)
            ),
            1,
        )
        for low, high in RANGES
    ]


def total(line: np.ndarray, loud: float) -> float:
    return round(
        float(
            10
            * np.log10(
                line[(RANGES[0][0] <= HERTZ) & (RANGES[-1][1] > HERTZ)].sum() / loud
                + 1e-14
            )
        ),
        1,
    )


def read(path: Path) -> tuple[np.ndarray, int]:
    try:
        return sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        command = [
            str(FFMPEG),
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-",
        ]
        return (
            np.frombuffer(
                subprocess.run(  # noqa: S603
                    command,
                    capture_output=True,
                    check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).stdout,
                "float32",
            )
            .reshape(-1, 2)
            .copy(),
            RATE,
        )


def softest(level: np.ndarray, awake: np.ndarray, seconds: float) -> float:
    size, _wide = (
        max(1, round(SOFT_S * RATE / HOP)),
        max(1, round(SHOWN_S * RATE / HOP)),
    )
    kept = np.where(awake, level, np.inf)
    calm = np.convolve(
        np.where(np.isfinite(kept), kept, 1.0), np.ones(size) / size, "same"
    )
    at = int(np.argmin(calm))
    return round(
        float(np.clip(at * HOP / RATE - SHOWN_S / 2, 0, max(0.0, seconds - SHOWN_S))), 2
    )


def of_stem(task: tuple[str, str, str]) -> dict:
    pauses.idle()
    song, stem, file = task
    wave, rate = read(pauses.DATA / file)
    if rate != RATE:
        step = np.gcd(rate, RATE)
        wave = resample_poly(wave, RATE // step, rate // step, axis=0).astype("float32")
    loud = pauses.noise.loudness(wave.mean(1)) if np.abs(wave).max() > 0 else None
    if not loud:
        return {
            "song": song,
            "stem": stem,
            "file": file,
            "seconds": round(len(wave) / RATE, 1),
            "sounds_s": 0.0,
        }
    channels = (
        [wave[:, 0]]
        if wave.shape[1] == 1 or np.abs(wave[:, 0] - wave[:, 1]).max() < 0.0001
        else [wave[:, 0], wave[:, 1]]
    )
    power = sum(powers(channel) for channel in channels) / len(channels)
    level = power[:, (HERTZ >= 100) & (HERTZ < 16000)].sum(1)
    awake = level > SILENT
    sounds = level > loud * 10 ** (-SOUNDS_DB / 10)
    row = {
        "song": song,
        "stem": stem,
        "file": file,
        "seconds": round(len(wave) / RATE, 1),
        "sounds_s": round(float(sounds.sum()) * HOP / RATE, 1),
        "silent_s": round(float((~awake).sum()) * HOP / RATE, 1),
        "softest_at": softest(level, awake, len(wave) / RATE),
    }
    rest = awake & ~sounds
    for name, mask in (("while_it_sounds", sounds), ("in_the_rest", rest)):
        if mask.sum() >= LEAST_FRAMES:
            line = most_noise(power[mask])
            row[name] = {"total": total(line, loud), "ranges": in_ranges(line, loud)}
    windows, size = ([], round(WINDOW_S * RATE / HOP))
    for start in range(0, len(power), round(STEP_S * RATE / HOP)):
        mask = sounds[start : start + size]
        if mask.sum() >= LEAST_FRAMES:
            windows.append(
                [
                    round(start * HOP / RATE, 1),
                    total(most_noise(power[start : start + size][mask]), loud),
                ]
            )
    return {**row, "windows": windows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How loud a steady noise can be at most under a stem, "
            "while it sounds: in every line of the spectrum the "
            "quietest twentieth of the moments bounds it, for the "
            "music can only add to it. Told in dB under the loud "
            "part, for the whole stem and for every 20 s."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    done = (
        {
            (row["song"], row["stem"])
            for row in map(
                json.loads, args.out.read_text(encoding="utf-8").splitlines()
            )
        }
        if args.out.exists()
        else set()
    )
    tasks = [
        (song["song"], name, stem["file"])
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
        for name, stem in sorted(
            song["stems"].items(), key=lambda each: each[0] != "instrumental"
        )
        if (song["song"], name) not in done
    ]
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        args.out.open("a", encoding="utf-8", newline="\n") as out,
    ):
        for row in pool.map(of_stem, tasks):
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
