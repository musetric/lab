from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft

QUARTERS = 4
SIZE = 2048
BANDS = ((45, 250), (250, 1500), (1500, 5000), (5000, 10000), (10000, 18000))
MINIMUM_RATE = 36000
DIMENSIONS = 2
ACTIVE_POWER = 1e-14


def db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-16))


def frame_power(audio: np.ndarray, rate: int) -> np.ndarray:
    if audio.ndim != DIMENSIONS or rate < MINIMUM_RATE or rate % QUARTERS:
        raise ValueError("Use channels last and a rate divisible by four")
    samples = rate // QUARTERS
    start = np.arange(0, len(audio), samples)
    power = np.square(audio, dtype=np.float64).mean(1)
    return np.add.reduceat(power, start) / np.diff(np.append(start, len(audio)))


def shape(audio: np.ndarray, rate: int) -> dict[str, np.ndarray]:
    level = frame_power(audio, rate)
    hop = rate // QUARTERS
    blocks = np.pad(audio, ((0, len(level) * hop - len(audio)), (0, 0)))
    blocks = blocks.reshape(len(level), hop, -1)
    channel = np.square(blocks).sum(1).argmax(1)
    selected = blocks[np.arange(len(level)), :, channel]
    frames = np.lib.stride_tricks.sliding_window_view(selected, SIZE, axis=1)[
        :, :: SIZE // 2
    ]
    windowed = frames * np.hanning(SIZE).astype(np.float32)
    power = np.abs(rfft(windowed, axis=2)) ** 2
    normalized = power.mean(1) / (SIZE**2 * 3 / 16)
    band_power = np.stack(
        [
            normalized[:, round(a * SIZE / rate) : round(b * SIZE / rate)].sum(1)
            for a, b in BANDS
        ],
        axis=1,
    )
    corr = irfft(power, axis=2)
    peaks = corr[:, :, rate // 750 : rate // 75].max(axis=2)
    periodic = np.median(peaks / np.maximum(corr[:, :, 0], 1e-14), axis=1)
    middle = normalized[:, round(1600 * SIZE / rate) : round(11000 * SIZE / rate)]
    flatness = np.exp(np.log(middle + 1e-18).mean(1)) / (middle.mean(1) + 1e-18)
    active = level > ACTIVE_POWER
    return {
        "db": db(level),
        "bands": db(band_power),
        "periodic": np.where(active, periodic, 0),
        "flatness": np.where(active, flatness, 0),
    }


def compare(
    source: np.ndarray, result: np.ndarray, reference: np.ndarray, rate: int
) -> dict[str, np.ndarray]:
    if (
        source.shape != result.shape
        or source.shape != reference.shape
        or not len(source)
    ):
        raise ValueError("Use three aligned non-empty signals")
    signals = {"input": source, "ours": result, "reference": reference}
    if any(not np.isfinite(s).all() for s in signals.values()):
        raise ValueError("Non-finite audio")
    measures = {}
    for name, audio in signals.items():
        measures.update({name + "_" + key: v for key, v in shape(audio, rate).items()})
    measures["removed_db"] = db(frame_power(source - result, rate))
    measures["reference_difference_db"] = db(frame_power(source - reference, rate))
    return measures
