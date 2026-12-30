from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from musetric_toolkit.stem_sources.locations import STEM_AUDIO

DATA = STEM_AUDIO
RATE, WINDOW, HOP = (44100, 4096, 1024)
LOW_HZ, HIGH_HZ, BANDS = (120, 8000, 48)
SMOOTH, LATE = (43, range(-2, 8))
SHIFTS = [
    round(second * RATE / HOP)
    for second in (
        7.3,
        11.9,
        17.1,
        23.7,
        31.3,
        41.9,
        -7.9,
        -12.7,
        -19.3,
        -27.1,
        -36.7,
        -47.3,
    )
]
LIVE_DB, SUNG_DB = (75, 30)


def levels(path: Path) -> np.ndarray:
    wave = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, WINDOW // 2), WINDOW
    )[::HOP]
    edges = (
        (np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 1) * WINDOW / RATE).round().astype(int)
    )
    shape, out = (
        np.hanning(WINDOW).astype("float32"),
        np.empty((len(frames), BANDS), "float32"),
    )
    for start in range(0, len(frames), 512):
        power = np.abs(np.fft.rfft(frames[start : start + 512] * shape, axis=1)) ** 2
        out[start : start + 512] = np.add.reduceat(
            power, edges[:-1], axis=1
        ) / np.maximum(np.diff(edges), 1)
    return 10 * np.log10(out + 1e-11)


def moving(level: np.ndarray, live: np.ndarray) -> np.ndarray:
    weight = (
        uniform_filter1d(live.astype("float32"), SMOOTH, axis=0, mode="constant")
        + 1e-06
    )
    mean = uniform_filter1d(
        np.where(live[:, None] if live.ndim == 1 else live, level, 0),
        SMOOTH,
        axis=0,
        mode="constant",
    )
    return np.clip(
        level - mean / (weight[:, None] if live.ndim == 1 else weight), -20, 20
    )


def likeness(first: np.ndarray, second: np.ndarray) -> float:
    return float(
        (first * second).sum() / np.sqrt((first**2).sum() * (second**2).sum() + 1e-09)
    )


def without(wanted: np.ndarray, other: np.ndarray) -> np.ndarray:
    return wanted - other * ((wanted * other).sum(0) / ((other**2).sum(0) + 1e-09))


def judged(
    part: np.ndarray, voice: np.ndarray, band: np.ndarray, among: np.ndarray
) -> dict | None:
    if among.sum() < RATE / HOP * 3:
        return None
    rows = np.flatnonzero(among)
    part, voice = (moving(part, among)[rows], moving(voice, among)[rows])
    left = without(part, voice)
    band = moving(band, np.ones(len(band), bool))

    def with_band(late: int) -> float:
        at = rows - late
        good = (at >= 0) & (at < len(band))
        return likeness(left[good], band[at[good]])

    found = max((with_band(late), late) for late in LATE)
    chance = [max(with_band(shift + late) for late in LATE) for shift in SHIFTS]
    return {
        "like": round(found[0], 3),
        "late_ms": round(found[1] * HOP / RATE * 1000),
        "chance": round(float(np.max(chance)), 3),
        "over": round(
            float((found[0] - np.mean(chance)) / (np.std(chance) + 0.005)), 1
        ),
        "seconds": round(len(rows) * HOP / RATE, 1),
    }


def measured(task: tuple) -> dict:
    song, track, voice_path, band_path, apart, networks = task
    voice, band = (levels(voice_path), levels(band_path))
    size = min(len(voice), len(band))
    voice, band = (voice[:size], band[:size])
    loud = voice.max(1)
    top = np.percentile(loud, 98)
    sung, live = (loud > top - SUNG_DB, loud > top - LIVE_DB)
    row = {"song": song, "track": track}
    for network in networks:
        path = apart / network / f"{song}.{track}.flac"
        if path.exists():
            part = levels(path)[:size]
            under = 10 * np.log10(
                np.mean(10 ** (part[sung] / 10)) / np.mean(10 ** (voice[sung] / 10))
            )
            row[network] = {
                "under_db": round(float(under), 1),
                "sung": judged(part, voice, band, sung),
                "pauses": judged(part, voice, band, live & ~sung),
            }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Does what a network takes out of a voice move like the "
            "band of its song? The networks are only the magnifying "
            "glass; the proof is our own band: the changes in level "
            "in 48 ranges are laid against those of the band at the "
            "right time and at twelve wrong ones, the voice's own "
            "changes taken away first. Apart for the singing and "
            "for the pauses."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument("--apart", type=Path, required=True)
    parser.add_argument("--networks", nargs="+", default=["app", "new", "old"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [
        (
            song["song"],
            track,
            DATA / stem["file"],
            DATA / song["stems"]["instrumental"]["file"],
            args.apart,
            args.networks,
        )
        for song in json.loads(args.list.read_text(encoding="utf-8"))
        if "instrumental" in song["stems"]
        for track, stem in song["stems"].items()
        if track != "instrumental"
        and (args.apart / args.networks[0] / f"{song['song']}.{track}.flac").exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(measured, tasks))
    args.out.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
