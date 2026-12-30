from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import musetric_toolkit.stem_sources.rounds.noise_in_voices as noise
from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import overloads

FINE_SECONDS = 0.005
MUTED = 1e-09
ENDS_ABOVE_DB = -25.0
JUMP_OVER = 12.0
JUMP_LEAST = 0.05
AROUND = 441


def abrupt_ends(voice: np.ndarray, loud: float) -> list[float]:
    size = int(FINE_SECONDS * noise.RATE)
    count = len(voice) // size
    power = (voice[: count * size].reshape(count, size).astype(np.float64) ** 2).mean(1)
    muted = power < MUTED * loud
    held = np.lib.stride_tricks.sliding_window_view(muted, 4).all(1)
    loud_enough = power > loud * 10 ** (ENDS_ABOVE_DB / 10)
    ends = np.flatnonzero(loud_enough[:-5] & held[2 : 2 + len(loud_enough) - 5])
    return [
        round(float(start * FINE_SECONDS), 2)
        for start, _ in noise.joined(noise.runs(np.isin(np.arange(count), ends)), 10)
    ]


def jumps(voice: np.ndarray) -> list[float]:
    step = np.abs(np.diff(voice.astype(np.float64)))
    count = len(step) // AROUND
    most = step[: count * AROUND].reshape(count, AROUND).max(1)
    second = np.sort(step[: count * AROUND].reshape(count, AROUND), axis=1)[:, -4]
    beside = np.maximum(np.pad(most, 1)[:-2], np.pad(most, 1)[2:])
    peak = np.abs(voice).max()
    found = np.flatnonzero(
        (most > JUMP_OVER * np.maximum(second, 1e-06))
        & (most > 4 * beside)
        & (most > JUMP_LEAST * peak)
    )
    return [round(float(index * AROUND / noise.RATE), 2) for index in found]


def faults(voice: np.ndarray) -> dict | None:
    loud = noise.loudness(voice)
    if loud is None:
        return None
    whole = noise.levels(voice, noise.MIDDLE, noise.MIDDLE // 2, 1)[:, 0]
    rests = whole < loud * 10 ** (noise.UNDER_VOICE_DB / 10)
    rate = noise.RATE / (noise.MIDDLE // 2)
    _peaks, flat = overloads.flat_share(voice.astype(np.float64))
    return {
        "loud_db": round(float(noise.decibels(loud)), 1),
        "sounds_seconds": round(float((~rests).sum() / rate), 1),
        "pause_seconds": round(float(rests.sum() / rate), 1),
        "muted_share": (
            round(float((whole[rests] < noise.SILENCE).mean()), 2)
            if rests.any()
            else None
        ),
        "flat_peaks_percent": round(100 * flat, 1),
        "abrupt_ends": abrupt_ends(voice, loud),
        "jumps": jumps(voice),
    }


def of_track(task: tuple[str, str, dict]) -> dict:
    ffmpeg, root, row = task
    return {
        "song": row["song"],
        "track": row["track"],
        "faults": faults(noise.read(ffmpeg, Path(root) / row["file"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Faults of a recording that are no sound of their own: "
            "flattened peaks, pauses muted to nothing, sounds that "
            "end within 5 ms in a muted stretch, and jumps of the "
            "waveform."
        )
    )
    parser.add_argument(
        "--tracks", type=Path, required=True, help="rows with song, track and file"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(
                of_track,
                [
                    (args.ffmpeg, str(args.root), row)
                    for row in json.loads(args.tracks.read_text(encoding="utf-8"))
                ],
            )
        )
    args.out.write_text(
        "[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(len(rows), "tracks")


if __name__ == "__main__":
    main()
