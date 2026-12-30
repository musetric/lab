from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SCALE = 2**23
STEREO = 2


def _recipe(row: dict) -> dict:
    recipe = row.get("raw_rebuild", row)
    if not recipe or not recipe.get("inputs"):
        raise ValueError("Missing raw rebuild recipe")
    return recipe


def _check(actual: str, expected: str, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch, got {actual}")


def pcm_sha256(signal: np.ndarray) -> str:
    if signal.dtype.kind != "i" or signal.dtype.itemsize != np.dtype(np.int32).itemsize:
        raise TypeError("Expected int32 PCM")
    data = np.ascontiguousarray(signal, dtype="<i4")
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def _read_member(zipped: zipfile.ZipFile, info: dict, rate: int) -> np.ndarray:
    member = info["raw_member"]
    payload = zipped.read(member)
    _check(hashlib.sha256(payload).hexdigest(), info["raw_file_sha256"], member)
    pcm, sr = sf.read(io.BytesIO(payload), dtype="int32", always_2d=True)
    if sr != rate or pcm.shape != (info["raw_frames"], info["raw_channels"]):
        raise ValueError(f"Unexpected sample rate or dimensions in {member}")
    _check(pcm_sha256(pcm), info["raw_pcm_s32le_sha256"], member + " PCM")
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
    _check(pcm_sha256(pcm), recipe["uncorrected_pcm_s32le_sha256"], "Rounded role")
    edits = recipe["corrections_pcm24"]
    if len(edits) != recipe["corrected_frames"]:
        raise ValueError("Incorrect number of rounding corrections")
    previous = -1
    for frame, left, right in edits:
        if not previous < frame < len(pcm) or max(abs(left), abs(right)) != 1:
            raise ValueError("Invalid PCM24 correction")
        pcm[frame] += np.array([left, right], dtype=np.int32) * 256
        previous = frame
    _check(pcm_sha256(pcm), recipe["raw_role_pcm_s32le_sha256"], "Raw role")
    return pcm


def rebuild(row: dict, archive_path: str | Path) -> np.ndarray:
    recipe = _recipe(row)
    if (recipe["channels"], recipe["bits"], recipe["sample_rate"]) != (2, 24, 44100):
        raise ValueError("Unsupported raw role format")
    frames = recipe["frames"]
    with Path(archive_path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
        _check(digest.hexdigest(), recipe["archive_sha256"], "Archive")
        stream.seek(0)
        mix = np.zeros((frames, 2), dtype=np.float64)
        with zipfile.ZipFile(stream) as zipped:
            for item in recipe["inputs"]:
                audio = _read_member(zipped, item, recipe["sample_rate"])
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
    _check(pcm_sha256(role), recipe["raw_role_pcm_s32le_sha256"], "Raw role")
    if recipe["requires_monitor_subtraction"]:
        if monitor is None or monitor.shape != (recipe["frames"], 1):
            raise ValueError("The exact mono monitor recording is required")
        _check(pcm_sha256(monitor), recipe["monitor_pcm_s32le_sha256"], "Monitor")
        result = role.astype(np.int64) - monitor
        if result.min() < -(2**31) or result.max() >= 2**31:
            raise ValueError("Monitor subtraction overflow")
        result = result.astype("<i4")
    elif monitor is not None:
        raise ValueError("This recipe uses the raw role directly")
    else:
        result = role
    _check(pcm_sha256(result), recipe["filter_input_pcm_s32le_sha256"], "Filter input")
    return result
