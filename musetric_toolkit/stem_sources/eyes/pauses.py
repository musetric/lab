from __future__ import annotations

import argparse
import ctypes
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

import musetric_toolkit.stem_sources.rounds.noise_in_voices as noise
import musetric_toolkit.stem_sources.rounds.voice_signal as voice
from musetric_toolkit.stem_sources.locations import STEM_AUDIO, STEM_PROJECT
from musetric_toolkit.stem_sources.output import emit

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = STEM_PROJECT
DATA = STEM_AUDIO
RATE, HOP, FRAMES = (44100, 441, 100)
SPLIT_HZ, LONG, SHORT = (400.0, 4096, 1024)
EDGES = np.concatenate([[20.0], np.geomspace(40, 16000, 53)])
CENTRES = np.sqrt(EDGES[:-1] * EDGES[1:])
MUTED = 2e-05
SUNG_DB, PERIODIC, SUNG_FRAMES, PAUSE_FRAMES = (-30.0, 0.5, 6, 25)
RANGES = ((40, 160), (160, 500), (500, 1500), (1500, 5000), (5000, 12000))
GROUP, OVER_MEDIAN = (16, 8.0)
CHORD_DB, CHORD_LINED, CHORD_FRAMES = (-24.0, 0.7, 10)
STROKES, PARTS = (((60, 400), (400, 4000), (4000, 16000)), 4)
IDLE = 64


def idle() -> None:
    if os.name != "nt":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), IDLE):
        raise ctypes.WinError(ctypes.get_last_error())


def runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(
        np.diff(np.concatenate([[0], np.asarray(mask).astype(np.int8), [0]]))
    ).reshape(-1, 2)


def powers(wave: np.ndarray, size: int, count: int, edges: np.ndarray) -> np.ndarray:
    pieces = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, (size // 2, size // 2 + HOP)), size
    )[::HOP][:count]
    shape, out = (
        np.hanning(size).astype("float32"),
        np.zeros((count, len(edges) - 1), "float32"),
    )
    scale = 2 / size / float((shape**2).sum())
    for start in range(0, len(pieces), 1024):
        power = (
            np.abs(np.fft.rfft(pieces[start : start + 1024] * shape, axis=1)) ** 2
            * scale
        )
        total = np.concatenate(
            [np.zeros((len(power), 1)), np.cumsum(power, axis=1)], axis=1
        )
        at = edges * size / RATE + 0.5
        whole = at.astype(int)
        reached = total[:, whole] + (at - whole) * (
            total[:, np.minimum(whole + 1, total.shape[1] - 1)] - total[:, whole]
        )
        out[start : start + 1024] = np.diff(reached, axis=1)
    return out


def in_lines(wave: np.ndarray, count: int) -> np.ndarray:
    pieces = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, (LONG // 2, LONG // 2 + HOP)), LONG
    )[::HOP][:count]
    shape, out = (
        np.hanning(LONG).astype("float32"),
        np.zeros((count, len(RANGES)), "float16"),
    )
    places = [slice(*(round(hertz * LONG / RATE) for hertz in pair)) for pair in RANGES]
    for start in range(0, count, 512):
        power = np.abs(np.fft.rfft(pieces[start : start + 512] * shape, axis=1)) ** 2
        for index, place in enumerate(places):
            part = power[:, place]
            size = GROUP if part.shape[1] >= GROUP else part.shape[1]
            part = part[:, : part.shape[1] // size * size].reshape(len(part), -1, size)
            high = part > OVER_MEDIAN * np.median(part, axis=2, keepdims=True)
            out[start : start + 512, index] = (part * high).sum((1, 2)) / (
                part.sum((1, 2)) + 1e-20
            )
    return out


def strokes(wave: np.ndarray, count: int, loud: float) -> np.ndarray:
    starts = np.linspace(0, count * HOP, count * PARTS, endpoint=False).astype(int)
    out = np.empty((count * PARTS, len(STROKES)), "float16")
    for index, pair in enumerate(STROKES):
        part = np.abs(
            sosfiltfilt(butter(4, pair, "bandpass", fs=RATE, output="sos"), wave)
        ).astype("float32")
        out[:, index] = 20 * np.log10(
            np.maximum.reduceat(part[: count * HOP], starts) / np.sqrt(loud) + 1e-07
        )
    return out


def more(path: Path, loud: float) -> dict[str, np.ndarray]:
    wave = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    count = len(wave) // HOP
    return {"lined": in_lines(wave, count), "strokes": strokes(wave, count, loud)}


def measured(path: Path) -> dict[str, np.ndarray]:
    wave = sf.read(path, dtype="float32", always_2d=True)[0]
    count = len(wave) // HOP
    highest = np.abs(wave[: count * HOP]).max(1).reshape(count, HOP).max(1)
    wave = wave.mean(1)
    loud = noise.loudness(wave)
    split = int(np.searchsorted(CENTRES, SPLIT_HZ))
    level = np.concatenate(
        [
            powers(wave, LONG, count, EDGES[: split + 1]),
            powers(wave, SHORT, count, EDGES[split:]),
        ],
        axis=1,
    )
    pitch = voice.pitch_of(resample_poly(wave, 160, 441).astype("float64"))
    hz, periodic = (
        np.pad(values, (0, max(0, count - len(values))))[:count]
        for values in (pitch.hz, pitch.periodicity)
    )
    return {
        "level": (10 * np.log10(level / loud + 1e-14)).astype("float16"),
        "hz": hz.astype("float32"),
        "periodic": periodic.astype("float16"),
        "muted": highest < MUTED,
        "loud_db": np.float32(10 * np.log10(loud)),
    }


def whole(level: np.ndarray, low: float = 60, high: float = 16000) -> np.ndarray:
    among = (low <= CENTRES) & (high >= CENTRES)
    return 10 * np.log10(
        (10 ** (level[:, among].astype("float32") / 10)).sum(1) + 1e-14
    )


def sung(
    level: np.ndarray, hz: np.ndarray, periodic: np.ndarray, lined: np.ndarray
) -> np.ndarray:
    loud = whole(level)
    out = np.zeros(len(loud), bool)
    voiced = (hz > 0) & (periodic >= PERIODIC) & (loud > SUNG_DB)
    chord = (lined[:, 1:3].max(1) >= CHORD_LINED) & (loud > CHORD_DB)
    for mask, least in ((voiced, SUNG_FRAMES), (chord, CHORD_FRAMES)):
        for start, stop in runs(mask):
            out[start:stop] |= stop - start >= least
    return out


def cut(singing: np.ndarray, muted: np.ndarray) -> list[tuple[int, int]]:
    return [
        (int(start), int(stop))
        for start, stop in runs(~singing & ~muted)
        if stop - start >= PAUSE_FRAMES
    ]


def voices_of(path: Path) -> list[tuple[str, str, str]]:
    songs = json.loads(path.read_text(encoding="utf-8"))
    return [
        (song["song"], track, stem["file"])
        for song in songs
        for track, stem in song["stems"].items()
        if track != "instrumental"
    ]


def of_voice(task: tuple[str, str, str, Path]) -> dict:
    song, track, file, out = task
    idle()
    kept = out / "frames" / f"{song}.{track}.npz"
    found = dict(np.load(kept)) if kept.exists() else measured(DATA / file)
    if "lined" not in found:
        found |= more(DATA / file, 10 ** (float(found["loud_db"]) / 10))
        np.savez(kept, **found)
    singing = sung(found["level"], found["hz"], found["periodic"], found["lined"])
    pauses = cut(singing, found["muted"])
    return {
        "song": song,
        "track": track,
        "file": file,
        "loud_db": round(float(found["loud_db"]), 1),
        "seconds": len(singing) / FRAMES,
        "sung": float(singing.sum()) / FRAMES,
        "muted": float(found["muted"].sum()) / FRAMES,
        "pauses": [[start / FRAMES, stop / FRAMES] for start, stop in pauses],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cut every voice of a list into singing, digital "
            "silence and pauses. Singing is what has a pitch and is "
            "loud enough, both together, so that breaths, last "
            "consonants and tails fall into the pauses."
        )
    )
    parser.add_argument("list", type=Path)
    parser.add_argument("--out", type=Path, default=DATA / "eyes" / "pauses")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    tasks = [(*each, args.out) for each in voices_of(args.list)]
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        (args.out / "pauses.jsonl").open("w", encoding="utf-8", newline="\n") as out,
    ):
        for row in pool.map(of_voice, tasks):
            out.write(json.dumps(row) + "\n")
            emit(
                row["song"],
                row["track"],
                f"{row['seconds']:.0f} s, sung {row['sung']:.0f}, muted {row['muted']:.0f}, pauses {len(row['pauses'])}",  # noqa: E501
                flush=True,
            )


if __name__ == "__main__":
    main()
