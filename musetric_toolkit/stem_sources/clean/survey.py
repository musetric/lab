from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.reverb import steepest_fall
from musetric_toolkit.stem_training.voice_noise import loudness, moments, told

RATE = 44100
EDGES = (20, 45, 70, 130, 250, 500, 1000, 2000, 4000, 8000, 16000)
LEAST_LIVE = 20
LIVE_FLOOR = 1e-10
DEAD_DB = -110
SIZE, HOP, BLOCK = 8192, 2048, 512


def read(path: Path, most: float | None = None) -> np.ndarray:
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        data = stream.read(
            int(most * rate) if most else -1, dtype="float32", always_2d=True
        )
    wave = torch.from_numpy(data.T.copy())
    if rate == RATE:
        return wave.numpy()
    frames = wave.shape[1]
    padded = ((frames + rate - 1) // rate) * rate
    spectrum = torch.fft.rfft(wave, n=padded)
    size = padded // rate * RATE
    converted = torch.zeros((wave.shape[0], size // 2 + 1), dtype=spectrum.dtype)
    count = min(converted.shape[1], spectrum.shape[1])
    converted[:, :count] = spectrum[:, :count]
    result = torch.fft.irfft(converted, n=size) * (size / padded)
    return result[:, : int(frames * RATE / rate)].numpy()


def floor(wave: np.ndarray) -> tuple[float, float | None, list[int] | None, int]:
    level = loudness(moments(wave))
    frames = np.lib.stride_tricks.sliding_window_view(wave, SIZE, axis=1)[:, ::HOP]
    window = np.hanning(SIZE)
    frequencies = np.fft.rfftfreq(SIZE, 1 / RATE)
    masks = [
        (frequencies >= low) & (frequencies < high)
        for low, high in itertools.pairwise(EDGES)
    ]
    powers = []
    live = []
    for start in range(0, frames.shape[1], BLOCK):
        part = frames[:, start : start + BLOCK]
        power = (
            (np.abs(np.fft.rfft(part * window, axis=2)) ** 2).mean(0)
            * 2
            / (window**2).sum()
            / SIZE
        )
        powers.append(np.stack([power[:, mask].sum(1) for mask in masks], 1))
        subframes = part.reshape(*part.shape[:2], 16, 512)
        live.append((subframes**2).mean((0, 3)).min(1) > LIVE_FLOOR)
    active = np.concatenate(live)
    count = int(active.sum())
    if count < LEAST_LIVE:
        return level, None, None, count
    bands = told(np.percentile(np.concatenate(powers)[active], 2, axis=0)) - level
    total = round(float(10 * np.log10((10 ** (bands / 10)).sum())), 1)
    return level, total, [round(float(value)) for value in bands], count


def to16(wave: np.ndarray) -> np.ndarray:
    mono = torch.from_numpy(wave.mean(0))
    size = ((len(mono) + RATE - 1) // RATE) * RATE
    frames = size // RATE * 16000
    spectrum = torch.fft.rfft(mono, n=size)
    return (
        torch.fft.irfft(spectrum[: frames // 2 + 1], n=frames) * (frames / size)
    ).numpy()


def look(path: Path) -> dict:
    wave = read(path)
    level, noise, bands, _ = floor(wave)
    try:
        steep = steepest_fall(to16(wave / max(1e-9, np.abs(wave).max())))
    except (IndexError, ValueError):
        steep = None
    return {
        "sec": round(wave.shape[1] / RATE, 1),
        "loud": round(float(level), 1),
        "floor": noise,
        "bands": bands,
        "steep": round(steep, 1) if steep is not None else None,
        "dead": round(float((moments(wave) < DEAD_DB).mean()), 2),
    }


def main() -> None:
    for line in sys.stdin:
        path = line.strip()
        try:
            fields = look(Path(path))
        except (OSError, RuntimeError, ValueError, IndexError) as error:
            fields = {"error": repr(error)[:160]}
        emit(json.dumps({"file": path, **fields}), flush=True)


if __name__ == "__main__":
    main()
