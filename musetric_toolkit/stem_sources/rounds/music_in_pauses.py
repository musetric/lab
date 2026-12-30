# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musetric_toolkit.stem_sources.locations import FFMPEG
from musetric_toolkit.stem_sources.output import emit

RATE = 16000
SIZE = 8192
HOP = SIZE // 2
UNDER_VOICE_DB = 25.0
SILENCE = 1e-05
LEAST_PIECES = 12
LOW_HZ, HIGH_HZ = (150.0, 7000.0)
VOICES = ("dry_lead", "double_harmony", "backing", "voices")


def read(ffmpeg: str, path: Path) -> np.ndarray:
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-",
    ]
    return np.frombuffer(
        subprocess.run(command, capture_output=True, check=True).stdout,  # noqa: S603
        np.float32,
    ).astype(np.float64)


def pieces(wave: np.ndarray) -> np.ndarray:
    count = max(0, (len(wave) - SIZE) // HOP + 1)
    return (
        np.lib.stride_tricks.as_strided(
            wave, (count, SIZE), (HOP * wave.itemsize, wave.itemsize)
        )
        if count
        else np.zeros((0, SIZE))
    )


def decibels(ratio: float) -> float:
    return round(float(20 * np.log10(max(ratio, 1e-09))), 1)


def in_pauses(voice: np.ndarray, others: np.ndarray) -> dict | None:
    length = min(len(voice), len(others))
    ours, theirs = (pieces(voice[:length].copy()), pieces(others[:length].copy()))
    quarters = ours.reshape(len(ours), 8, -1)
    loudest = np.sqrt((quarters**2).mean(2)).max(1)
    least = np.sqrt((quarters**2).mean(2)).min(1)
    level = np.sqrt((ours**2).mean(1))
    if not (level > SILENCE).any():
        return None
    loud = (
        float(np.percentile(level[level > 10 ** (-60 / 20)], 90))
        if (level > 10 ** (-60 / 20)).any()
        else float(level.max())
    )
    rest = (
        (loudest < loud * 10 ** (-UNDER_VOICE_DB / 20))
        & (least > SILENCE)
        & (np.sqrt((theirs**2).mean(1)) > 0.001)
    )
    found = {
        "loud_db": decibels(loud),
        "seconds": round(float(rest.sum() * HOP / RATE), 1),
    }
    if rest.sum() < LEAST_PIECES:
        return found
    window = np.hanning(SIZE)
    ours, theirs = (
        np.fft.rfft(ours[rest] * window),
        np.fft.rfft(theirs[rest] * window),
    )
    hertz = np.fft.rfftfreq(SIZE, 1 / RATE)
    band = (hertz > LOW_HZ) & (hertz < HIGH_HZ)
    ours, theirs = (ours[:, band], theirs[:, band])
    own, other = ((np.abs(ours) ** 2).sum(0), (np.abs(theirs) ** 2).sum(0))
    chance = 1 / rest.sum()
    same = np.abs((ours * theirs.conj()).sum(0)) ** 2 / np.maximum(own * other, 1e-30)
    same = np.clip((same - chance) / (1 - chance), 0, None)
    share = float((same * own).sum() / max(own.sum(), 1e-30))
    whole = np.sqrt(own.sum() * 2 / SIZE / (window**2).sum() / rest.sum())
    answer = theirs.conj() * (ours * 1.0)
    each = np.abs(answer.sum(0)) / np.maximum(other, 1e-30)
    made = np.sqrt(
        (np.abs(theirs) ** 2 * each**2).sum(1) * 2 / SIZE / (window**2).sum()
    )
    times = np.flatnonzero(rest) * HOP / RATE
    best = [round(float(times[index]), 1) for index in np.argsort(-made)[:20]]
    return {
        **found,
        "all_db": decibels(whole / loud),
        "music_db": decibels(whole * np.sqrt(share) / loud),
        "share": round(share, 3),
        "loudest_at": best,
    }


def of_song(task: tuple[str, str, dict]) -> dict:
    ffmpeg, root, song = task
    waves = {
        name: read(ffmpeg, Path(root) / stem["file"])
        for name, stem in song["stems"].items()
    }
    rooms = [
        read(ffmpeg, Path(root) / room["file"]) for room in song.get("rooms") or []
    ]
    length = max(len(wave) for wave in [*waves.values(), *rooms])
    whole = np.zeros(length)
    for wave in [*waves.values(), *rooms]:
        whole[: len(wave)] += wave
    tracks = {}
    for name in VOICES:
        if name in waves:
            others = whole.copy()
            others[: len(waves[name])] -= waves[name]
            tracks[name] = in_pauses(waves[name], others)
    return {"song": song["song"], "tracks": tracks}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "How much of the other tracks is heard in the pauses of "
            "each voice, such as the music of the singer's "
            "headphones: the part of the sound in the pauses that "
            "one fixed filter makes out of the rest of the song."
        )
    )
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder with the data of all rounds",
    )
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    songs = json.loads(args.songs.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(of_song, [(args.ffmpeg, str(args.root), song) for song in songs])
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    emit(len(rows), "songs")


if __name__ == "__main__":
    main()
