from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.multitracks.raw_takes import check, pcm_sha256

if TYPE_CHECKING:
    from collections.abc import Iterable

SCALE = 2**23
STEREO = 2


def _recipe(row: dict) -> dict:
    recipe = row.get("raw_rebuild", row)
    if not recipe or not recipe.get("inputs"):
        raise ValueError("Missing raw rebuild recipe")
    return recipe


def _placed(pcm: np.ndarray, info: dict) -> np.ndarray:
    audio = pcm.astype(np.float64) / 2**31
    if not info["stereo_independent"]:
        audio = np.repeat(audio.mean(axis=1, keepdims=True), 2, axis=1)
    if audio.shape[1] != STEREO:
        raise ValueError("Expected a two-channel role")
    return audio * float(info["gain"]) * np.asarray(info["sides"], dtype=np.float64)


def _weight(frames: int, cuts: list, index: int) -> np.ndarray:
    edges = [0, *(start for start, _ in cuts), frames]
    if not 0 <= index <= len(cuts):
        raise ValueError("Invalid passage index")
    weights = np.zeros(frames, dtype=np.float64)
    weights[edges[index] : edges[index + 1]] = 1.0
    for j in (index - 1, index):
        if j < 0 or j >= len(cuts):
            continue
        start, size = cuts[j]
        if start < 0 or size <= 0 or start + size > frames:
            raise ValueError("Invalid crossfade")
        ramp = (np.arange(size) + 0.5) / size
        weights[start : start + size] = ramp if j < index else 1.0 - ramp
    return weights


def _quantize(signal: np.ndarray, recipe: dict) -> np.ndarray:
    signal *= float(recipe["final_gain"])
    signal *= SCALE
    np.rint(signal, out=signal)
    np.clip(signal, -SCALE, SCALE - 1, out=signal)
    pcm = signal.astype("<i4") << 8
    check(pcm_sha256(pcm), recipe["uncorrected_pcm_s32le_sha256"], "Rounded role")
    edits = recipe["corrections_pcm24"]
    if len(edits) != recipe["corrected_frames"]:
        raise ValueError("Incorrect number of rounding corrections")
    previous = -1
    for frame, left, right in edits:
        if not previous < frame < len(pcm) or max(abs(left), abs(right)) != 1:
            raise ValueError("Invalid PCM24 correction")
        pcm[frame] += np.array([left, right], dtype=np.int32) * 256
        previous = frame
    check(pcm_sha256(pcm), recipe["raw_role_pcm_s32le_sha256"], "Raw role")
    return pcm


def rebuild(row: dict, takes: Iterable[tuple[dict, np.ndarray]]) -> np.ndarray:
    recipe = _recipe(row)
    if (recipe["channels"], recipe["bits"], recipe["sample_rate"]) != (2, 24, 44100):
        raise ValueError("Unsupported raw role format")
    frames = recipe["frames"]
    mix = np.zeros((frames, 2), dtype=np.float64)
    for item, pcm in takes:
        audio = _placed(pcm, item)
        count = min(frames, len(audio))
        for index in item["selected"]:
            weights = _weight(frames, item["crossfades"], index)
            mix[:count] += weights[:count, None] * audio[:count]
    return _quantize(mix, recipe)


def filter_input(
    row: dict, role: np.ndarray, monitor: np.ndarray | None = None
) -> np.ndarray:
    recipe = _recipe(row)
    if role.shape != (recipe["frames"], 2):
        raise ValueError("Unexpected raw role dimensions")
    check(pcm_sha256(role), recipe["raw_role_pcm_s32le_sha256"], "Raw role")
    if recipe["requires_monitor_subtraction"]:
        if monitor is None or monitor.shape != (recipe["frames"], 1):
            raise ValueError("The exact mono monitor recording is required")
        check(pcm_sha256(monitor), recipe["monitor_pcm_s32le_sha256"], "Monitor")
        result = role.astype(np.int64) - monitor
        if result.min() < -(2**31) or result.max() >= 2**31:
            raise ValueError("Monitor subtraction overflow")
        result = result.astype("<i4")
    elif monitor is not None:
        raise ValueError("This recipe uses the raw role directly")
    else:
        result = role
    check(pcm_sha256(result), recipe["filter_input_pcm_s32le_sha256"], "Filter input")
    return result
