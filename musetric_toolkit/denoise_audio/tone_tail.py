from __future__ import annotations

import numpy as np

from musetric_toolkit.denoise_audio.parameters import RATE


def design(
    frames: np.ndarray, rate: int, start: float, frequencies: np.ndarray
) -> np.ndarray:
    phase = 2 * np.pi * frequencies * (frames / rate - start)[:, None]
    return np.concatenate((np.cos(phase), np.sin(phase)), axis=1)


def adjust_end(noise: np.ndarray, spec: dict) -> np.ndarray:
    rate, start = spec["sample_rate"], spec["from_s"]
    first = round(start * rate)
    if (
        rate != RATE
        or not 0 <= first < spec["end_frame"] <= len(noise)
        or spec["crossfade_s"] <= 0
    ):
        raise ValueError("Invalid tone transition")
    frames = np.arange(first, len(noise))
    hz = np.asarray(spec["tones_hz"], dtype=np.float64)
    coeff = np.asarray(spec["coefficients"], dtype=np.float64)
    if coeff.shape != (2 * len(hz), noise.shape[1]):
        raise ValueError("Unexpected shape of tone coefficients")
    gains = np.interp(
        frames / rate, np.asarray(spec["gain_frames"]) / rate, spec["gain_values"]
    )
    gains[frames >= spec["end_frame"]] = 0
    tones = np.empty((len(frames), noise.shape[1]))
    for k in range(0, len(frames), 16384):
        section = frames[k : k + 16384]
        tones[k : k + len(section)] = design(section, rate, start, hz) @ coeff
    blend = 0.5 - 0.5 * np.cos(
        np.pi * np.clip((frames / rate - start) / spec["crossfade_s"], 0, 1)
    )
    result = noise.copy()
    tail = (1 - blend)[:, None] * noise[first:] + (blend * gains)[:, None] * tones
    result[first:] = np.rint(tail * 2**23) / 2**23
    return result
