# ruff: noqa: PLR2004
from __future__ import annotations

import numpy as np
from scipy import ndimage

RATE = 44100
HOP = 256
FULL = 2**23


def spectra(samples: np.ndarray, taper: np.ndarray, indices: np.ndarray) -> np.ndarray:
    size = len(taper)
    padded = np.pad(samples, size)
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP]
    return np.fft.rfft(frames[indices] * taper, axis=1)


def frame_count(length: int, size: int) -> int:
    return (length + size) // HOP + 1


def reference(audio: np.ndarray, earlier: np.ndarray, settings: dict) -> np.ndarray:
    gain = 10 ** (settings["gain_db"] / 20)
    result = np.rint(audio * (gain * FULL)) - np.rint((audio - earlier) * (gain * FULL))
    return result / FULL / settings["normalization"]


def power(samples: np.ndarray, taper: np.ndarray) -> np.ndarray:
    count = frame_count(len(samples), len(taper))
    values = np.empty((count, len(taper) // 2 + 1))
    for first in range(0, count, 1200):
        section = np.arange(first, min(first + 1200, count))
        values[section] = np.abs(spectra(samples[:, 0], taper, section)) ** 2
        values[section] += np.abs(spectra(samples[:, 1], taper, section)) ** 2
    values /= 2 * np.square(taper).sum()
    ndimage.maximum_filter(values, size=(3, 3), output=values)
    return values


def intervals(mask: np.ndarray) -> list[list[int]]:
    return (
        np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), 1))).reshape(-1, 2).tolist()
    )


def measure_whine(
    audio: np.ndarray,
    corrected: np.ndarray,
    other: np.ndarray,
    tones: list[float],
    factors: list[float],
) -> list[dict]:
    size = 2048
    taper = np.sqrt(np.hanning(size + 1)[:size])
    frequency = np.fft.rfftfreq(size, 1 / RATE)
    primary, secondary, raw = (power(a, taper) for a in (corrected, other, audio))
    time = (np.arange(len(primary)) * HOP - size / 2) / RATE
    patches = []
    for tone in tones:
        region = np.flatnonzero(
            (frequency > tone * min(factors) * 0.93 - 40)
            & (frequency < tone * max(factors) * 1.03 + 40)
        )
        span = slice(int(region[0]), int(region[-1]) + 1)
        path = primary[:, span].max(axis=1)
        alone = path[(raw[:, span].max(axis=1) < path * 2) & (path > 1e-9)]
        if len(alone) < 200:
            continue
        typical = np.quantile(alone, 0.9)
        loud = (
            (primary[:, span] > 4 * typical)
            & (primary[:, span] > 4 * secondary[:, span])
            & (raw[:, span] > 4 * typical)
        )
        labels, _ = ndimage.label(ndimage.binary_dilation(loud, np.ones((5, 5))))
        qualifies = np.bincount(labels[loud]) >= 3
        accepted = np.flatnonzero(qualifies)
        hit = np.isin(labels, accepted[accepted > 0]).any(axis=1)
        hit &= ~((time > 69.6) & (time < 69.9))
        if hit.any():
            patches.append(
                dict(hz=tone, bins=[span.start, span.stop], ranges=intervals(hit))
            )
    return patches


def add_delta(
    original: np.ndarray,
    values: np.ndarray,
    taper: np.ndarray,
    indices: np.ndarray,
    periodic: bool,
) -> np.ndarray:
    size = len(taper)
    correction = np.zeros(len(original) + 2 * size)
    parts = np.fft.irfft(values, n=size, axis=1) * taper
    for first, piece in zip(indices * HOP, parts, strict=True):
        correction[first : first + size] += piece
    if periodic:
        correction /= np.square(taper).sum() / HOP
    else:
        phase = np.zeros(HOP)
        for segment in taper.reshape(-1, HOP)[::-1]:
            phase += segment * segment
        correction /= np.resize(phase, len(correction))
    return original + correction[size : size + len(original)]


def apply_whine(
    audio: np.ndarray, corrected: np.ndarray, other: np.ndarray, patches: list[dict]
) -> np.ndarray:
    taper = np.sqrt(np.hanning(2049)[:-1])
    count = frame_count(len(audio), len(taper))
    masks, activity = [], np.zeros(count, dtype=bool)
    for patch in patches:
        active = np.zeros(count, dtype=bool)
        for a, b in patch["ranges"]:
            active[a:b] = True
        expanded = ndimage.binary_dilation(active, np.ones(9))
        blend = np.convolve(expanded, np.ones(5) / 5, mode="same")
        activity |= blend > 0
        masks.append((patch["bins"], blend))
    indices = np.flatnonzero(activity)
    mask = np.zeros((len(indices), 1025))
    for (a, b), blend in masks:
        mask[:, a:b] = np.maximum(mask[:, a:b], blend[indices, None])
    output = np.empty_like(corrected)
    for side in range(audio.shape[1]):
        change = spectra(other[:, side], taper, indices) - spectra(
            corrected[:, side], taper, indices
        )
        output[:, side] = add_delta(
            corrected[:, side], mask * change, taper, indices, True
        )
    return (
        np.rint(np.where(audio.any(1, keepdims=True), output, corrected) * FULL) / FULL
    )


def manual_adjustment(  # noqa: C901
    audio: np.ndarray, noise: np.ndarray, spec: dict, earlier: np.ndarray | None = None
) -> np.ndarray:
    start, stop = spec["edit_frames"]
    signal = audio[start:stop]
    source = noise[start:stop]
    if "reference" in spec:
        if earlier is None or earlier.shape != noise.shape:
            raise ValueError("Earlier full noise estimate required")
        alternative = reference(signal, earlier[start:stop], spec["reference"])
    size = 1024
    taper = np.hanning(size)
    frequency = np.fft.rfftfreq(size, 1 / RATE)
    changes = spec["manual_changes"]
    times = (np.arange(frame_count(len(signal), size)) * HOP - size / 2) / RATE
    active = np.zeros(len(times), dtype=bool)
    for key in ("as_on_the_page", "whole_into_the_noise", "down_to_beside"):
        for a, b, _, _ in changes.get(key, []):
            active |= (times >= a - 0.02) & (times <= b + 0.02)
    indices = np.flatnonzero(active)
    centers = times[indices]

    def region(
        a: float, b: float, low: float, high: float, soften: float
    ) -> np.ndarray:
        time = np.clip(
            np.minimum((centers - a) / soften + 1, (b - centers) / soften + 1), 0, 1
        )
        area = np.clip(
            np.minimum((frequency - low) / 45 + 1, (high - frequency) / 45 + 1), 0, 1
        )
        return time[:, None] * area[None, :]

    weight = np.zeros((len(indices), len(frequency)))
    transfer, reduce = weight.copy(), weight.copy()
    for patch in changes.get("as_on_the_page", []):
        weight = np.maximum(weight, region(*patch, 0.015))
    for patch in changes.get("whole_into_the_noise", []):
        transfer = np.maximum(transfer, region(*patch, 0.012))
    if changes.get("down_to_beside"):
        prior = np.arange(indices[0] - 1, indices[-1] + 2)
        levels = np.abs(spectra((signal - source).mean(axis=1), taper, prior)) ** 2
        power = np.maximum(0, ndimage.uniform_filter(levels, 3, mode="nearest"))[
            indices - prior[0]
        ]
        for a, b, lo, hi in changes["down_to_beside"]:
            sides = ((frequency > lo - 350) & (frequency < lo - 60)) | (
                (frequency > hi + 60) & (frequency < hi + 350)
            )
            reference_power = np.exp(np.log(power[:, sides] + 1e-20).mean(axis=1))[
                :, None
            ]
            amount = 1 - np.sqrt(np.minimum(1, reference_power / (power + 1e-20)))
            reduce = np.maximum(reduce, region(a, b, lo, hi, 0.008) * amount)
    output = noise.copy()
    for side in range(signal.shape[1]):
        baseline = spectra(source[:, side], taper, indices)
        observed = spectra(signal[:, side], taper, indices)
        chosen = baseline.copy()
        if changes.get("as_on_the_page"):
            chosen += weight * (
                spectra(alternative[:, side], taper, indices) - baseline
            )
        chosen += transfer * (observed - chosen)
        chosen += reduce * (observed - baseline)
        adjusted = add_delta(source[:, side], chosen - baseline, taper, indices, False)
        if spec["protect_zeros"]:
            adjusted[~signal.any(axis=1)] = source[~signal.any(axis=1), side]
        output[start:stop, side] = np.rint(adjusted * FULL) / FULL
    if "whine_windows" in spec:
        return apply_whine(audio, output, alternative, spec["whine_windows"])
    return output
