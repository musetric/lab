from __future__ import annotations

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import pcm_hash
from musetric_toolkit.denoise_audio.parameters import SCALE


def _move(
    operation: dict,
    rate: int,
    donor: np.ndarray,
    receiver: np.ndarray,
) -> None:
    a, b = operation["start_sample"], operation["end_sample"]
    low, high = operation["low_hz"], operation["high_hz"]
    fade = operation["explicit_fade_s"]
    fade_samples = rate * (0.04 if fade is None else fade)
    if not 0 <= low < high <= rate / 2 or not fade_samples > 0:
        raise ValueError("Invalid repair frequency range or fade")
    start, stop = max(0, a - 2 * rate), min(len(donor), b + 2 * rate)
    spectrum = np.fft.rfft(donor[start:stop].astype(float), axis=0)
    n = stop - start
    hz = np.arange(len(spectrum)) * rate / n
    edge = 3
    band = np.clip((hz - low + edge) / edge, 0, 1) * np.clip(
        (high + edge - hz) / edge, 0, 1
    )
    spectrum *= (0.5 - 0.5 * np.cos(np.pi * band))[:, None]
    samples = np.arange(start, stop)
    distance = np.minimum(samples - a, b - samples) / fade_samples
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip(distance, 0, 1))
    moved = np.rint(np.fft.irfft(spectrum, n, axis=0) * ramp[:, None]).astype(np.int32)
    donor[start:stop] -= moved
    receiver[start:stop] += moved


def _operations(row: dict) -> list[dict]:
    spec = row["raw_rebuild"]
    post = row["manual_review"]["post_filter"]
    before, after = spec["layers_before_manual"], spec["layers_after_manual"]
    if not post or not after or not post["operations"]:
        raise ValueError("No post-filter repairs for this track")
    if (
        post["input_sha256"] != before["input"]["sha256"]
        or before["input"]["pcm_s32le_sha256"] != after["input"]["pcm_s32le_sha256"]
        or post["output_sha256"] != after["cleaned"]["sha256"]
        or len(post["operations"]) != spec["manual_repair_count"]
    ):
        raise ValueError("Repairs do not match the selected raw recipe")
    return post["operations"]


def repair(
    row: dict,
    audio: np.ndarray,
    cleaned: np.ndarray,
    taken: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer the documented bands only between verified archive layers."""
    operations = _operations(row)
    spec = row["raw_rebuild"]
    before, after = spec["layers_before_manual"], spec["layers_after_manual"]
    for name, signal in (("input", audio), ("cleaned", cleaned), ("taken", taken)):
        if (
            signal.shape != (spec["frames"], spec["channels"])
            or not np.isfinite(signal).all()
            or pcm_hash(signal) != before[name]["pcm_s32le_sha256"]
        ):
            raise ValueError(f"Wrong pre-edit {name} PCM")
    rate = spec["sample_rate"]
    voice = np.rint(cleaned * SCALE).astype(np.int32)
    noise = np.rint(taken * SCALE).astype(np.int32)
    for operation in operations:
        a, b = operation["start_sample"], operation["end_sample"]
        if not 0 <= a < b <= len(audio):
            raise ValueError("Repair is outside the recording")
        match operation["action"]:
            case "restore_input":
                voice[a:b] = np.rint(audio[a:b] * SCALE).astype(np.int32)
                noise[a:b] = 0
            case "move_to_voice":
                _move(operation, rate, noise, voice)
            case "move_to_noise":
                _move(operation, rate, voice, noise)
            case _:
                raise ValueError("Unknown raw repair")
    result = voice / SCALE, noise / SCALE
    for name, signal in (("cleaned", result[0]), ("taken", result[1])):
        if pcm_hash(signal) != after[name]["pcm_s32le_sha256"]:
            raise ValueError(f"Wrong post-edit {name} PCM")
    return result
