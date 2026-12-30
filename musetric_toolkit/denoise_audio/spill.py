from numbers import Real

import numpy as np

from musetric_toolkit.denoise_audio import tensors
from musetric_toolkit.denoise_audio.headphone_band import (
    FULL,
    RATE,
    SHORTEST_REST,
    three_layers,
)

MIN_SECONDS = 4
TIME_AND_CHANNELS = 2
REST_BOUNDS = 2


def _samples(sound: np.ndarray, name: str) -> np.ndarray:
    if (
        not isinstance(sound, np.ndarray)
        or sound.dtype != np.float64
        or sound.ndim != TIME_AND_CHANNELS
        or sound.shape[1] not in (1, 2)
        or len(sound) < MIN_SECONDS * RATE
    ):
        raise ValueError(
            f"{name} must have at least four seconds of mono or stereo"
            " float64 samples at 44100 Hz, shaped (frames, channels)"
        )
    if not np.isfinite(sound).all() or sound.min() < -1 or sound.max() >= 1:
        raise ValueError(f"Invalid normalized samples in {name}")
    pcm = np.rint(sound.T * FULL)
    if pcm.max() >= FULL:
        raise ValueError(f"{name} exceeds the 24-bit range after rounding")
    return pcm.astype(np.int64)


def _checked_rests(
    rests: list[tuple[float, float]], frames: int
) -> list[tuple[float, float]]:
    if not isinstance(rests, list):
        raise ValueError("Expected a list of vocal rests in seconds")
    previous_end = 0.0
    valid = []
    for interval in rests:
        if (
            not isinstance(interval, (list, tuple))
            or len(interval) != REST_BOUNDS
            or not all(
                isinstance(t, Real) and not isinstance(t, bool) for t in interval
            )
        ):
            raise ValueError("Each vocal rest needs a start and end in seconds")
        start, end = map(float, interval)
        if not previous_end <= start < end <= frames / RATE:
            raise ValueError("Vocal rests must be ordered, disjoint and in bounds")
        valid.append((start, end))
        previous_end = end
    if not any(end - start > SHORTEST_REST for start, end in valid):
        raise ValueError("No vocal rests long enough for the spill fit")
    return valid


def split_spill(
    audio: np.ndarray,
    cleaned: np.ndarray,
    band: np.ndarray,
    rests: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    recording = _samples(audio, "Recording")
    cut = _samples(cleaned, "Cleaned voice")
    played = _samples(band, "Accompaniment").astype(np.float32) / FULL
    if recording.shape != cut.shape or played.shape[1] != len(audio):
        raise ValueError("Match the cut to the recording and align the accompaniment")
    intervals = _checked_rests(rests, len(audio))
    voice, noise, bleed, fits = three_layers(
        recording, cut, played, intervals, device=str(tensors.DEVICE)
    )
    if bleed.min() < -FULL or bleed.max() >= FULL:
        raise ValueError("Spill exceeds the 24-bit range")
    if not np.array_equal(voice + noise + bleed, recording):
        raise ValueError("The three layers do not sum to the 24-bit recording")
    return (
        voice.T / FULL,
        noise.T / FULL,
        bleed.T / FULL,
        {"rests": intervals, "fits": fits},
    )
