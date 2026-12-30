import math
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100
CHANNELS = 2
WINDOW = 15 * RATE
LIMIT = RATE // 10
MIN_CORRELATION = 0.95
MIN_RMS = 1e-4
BLOCK = 65536


def mid_side(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, right = samples.T
    return (left + right) / 2, (left - right) / 2


def best_delay(mid: np.ndarray, side: np.ndarray) -> tuple[int, float]:
    size = 1 << (2 * len(mid) - 1).bit_length()
    product = np.fft.rfft(side, size) * np.conj(np.fft.rfft(mid, size))
    correlation = np.fft.irfft(product, size)
    near = np.concatenate((correlation[-LIMIT:], correlation[: LIMIT + 1]))
    index = int(np.abs(near).argmax())
    scale = np.linalg.norm(side) * np.linalg.norm(mid) + 1e-12
    return index - LIMIT, float(near[index] / scale)


def measure_delay(stream: sf.SoundFile) -> dict:
    if stream.samplerate != RATE or stream.channels != CHANNELS:
        raise ValueError("Expected stereo audio sampled at 44100 Hz")
    delays = set()
    levels = []
    scores = []
    for samples in stream.blocks(blocksize=WINDOW, dtype="float64"):
        if len(samples) < WINDOW:
            break
        mid, side = mid_side(samples)
        rms = math.sqrt(np.square(mid).mean())
        if rms < MIN_RMS:
            continue
        delay, score = best_delay(mid, side)
        if not delay or not math.isfinite(score) or abs(score) < MIN_CORRELATION:
            raise ValueError("No consistent delayed copy in the side channel")
        delays.add(delay)
        scores.append(abs(score))
        levels.append(20 * math.log10(math.sqrt(np.square(side).mean()) / rms))
    if len(delays) != 1:
        raise ValueError("A single nonzero delay must match across active windows")
    return {
        "delay_samples": delays.pop(),
        "sample_rate": RATE,
        "active_windows": len(levels),
        "minimum_correlation": min(scores),
        "median_side_db": float(np.median(levels)),
    }


def split_delay(source: Path, destination: Path) -> dict:
    with sf.SoundFile(source) as stream:
        result = measure_delay(stream)
        stream.seek(0)
        destination.mkdir(parents=True, exist_ok=False)
        with (
            sf.SoundFile(
                destination / "dry_lead.flac", "x", RATE, CHANNELS, "PCM_24"
            ) as center,
            sf.SoundFile(
                destination / "fx.flac", "x", RATE, CHANNELS, "PCM_24"
            ) as effect,
        ):
            for samples in stream.blocks(blocksize=BLOCK, dtype="float64"):
                mid, side = mid_side(samples)
                center.write(np.column_stack((mid, mid)))
                effect.write(np.column_stack((side, -side)))
        result["frames"] = len(stream)
    return result
