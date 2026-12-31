from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from musetric_toolkit.denoise_audio import tensors
from musetric_toolkit.denoise_audio.conditioning import corrected_cut
from musetric_toolkit.denoise_audio.editions.profiles import FIXED_LINES, STEADY_CUT
from musetric_toolkit.denoise_audio.leakage import remove_leakage
from musetric_toolkit.denoise_audio.noise_floor import noise_of
from musetric_toolkit.denoise_audio.parameters import (
    MAX_CHANNELS,
    MINIMUM_SECONDS,
    RATE,
    SCALE,
    settings,
)
from musetric_toolkit.denoise_audio.prepare_spill import prepare_spill
from musetric_toolkit.denoise_audio.spill import split_spill
from musetric_toolkit.denoise_audio.without_hum import without_hum

MIN_RATE = 8000
MAX_RATE = 192000
MATRIX_AXES = 2
MAINS_HZ = 50


@dataclass(frozen=True)
class Inputs:
    reference: np.ndarray | None = None
    donors: tuple[np.ndarray, ...] = ()
    preparation: dict | None = None


@dataclass(frozen=True)
class Layers:
    estimate: np.ndarray
    remainder: np.ndarray
    details: dict
    bleed: np.ndarray | None = None

    def arrays(self) -> dict[str, np.ndarray]:
        result = {"estimate": self.estimate, "remainder": self.remainder}
        if self.bleed is not None:
            result["bleed"] = self.bleed
        return result


def samples(audio: np.ndarray) -> np.ndarray:
    values = np.asarray(audio)
    if values.ndim == 1:
        values = values[:, None]
    if (
        values.ndim != MATRIX_AXES
        or values.shape[1] not in (1, MAX_CHANNELS)
        or not len(values)
    ):
        raise ValueError("Use a nonempty mono or stereo array with frames first")
    if (
        values.dtype.kind == "i"
        and values.dtype.itemsize <= np.dtype(np.int32).itemsize
    ):
        values = values.astype(np.float64) / float(-np.iinfo(values.dtype).min)
    elif values.dtype.kind == "f":
        values = np.ascontiguousarray(values, dtype=np.float64)
    else:
        raise ValueError("Expected floating point samples or signed PCM up to 32 bits")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite audio samples")
    return values


def resampled(signal: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return signal
    factor = math.gcd(rate, target)
    return np.ascontiguousarray(
        resample_poly(signal, target // factor, rate // factor, axis=0)
    )


def reference_for(
    audio: np.ndarray, assets: Inputs, rate: int, target: int
) -> np.ndarray:
    if assets.reference is None:
        raise ValueError("A synchronized accompaniment is required")
    reference = samples(assets.reference)
    if len(reference) != len(audio):
        raise ValueError("Reference and input have unequal frame counts")
    return resampled(reference, rate, target)


def cut_layer(
    audio: np.ndarray, rate: int, method: str, p: dict, donors: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, dict]:
    if method == "hum50":
        mono = audio.mean(1)
        return np.repeat(
            (mono - without_hum(mono, rate))[:, None], audio.shape[1], axis=1
        ), dict(mains_hz=50, mode="mid")
    if method == "floor":
        found = noise_of(audio, rate, sings=p["vocal"])
        return found.noise, found.told
    if method == "fixed_lines":
        asked = {}
        if p["refused_hz"]:
            asked["refused_hz"] = tuple(p["refused_hz"])
        if p["highest_hz"] is not None:
            asked["highest_hz"] = p["highest_hz"]
        layer, lines = FIXED_LINES[p["profile"]](
            audio, rate, tuple(p["fit_hz"]), **asked
        )
        return layer, dict(lines=lines)
    if method == "bleed":
        return np.zeros_like(audio), {}
    return corrected_cut(audio, rate, p, donors)


def grid(values: np.ndarray) -> np.ndarray:
    return np.rint(values * SCALE) / SCALE


def run_method(
    audio: np.ndarray, method: str, p: dict, assets: Inputs, rate: int
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    bleed = None
    if assets.preparation is not None:
        if method != "steady" or rate != RATE or assets.reference is None:
            raise ValueError(
                "Pre-cleaning needs a synced reference and steady at 44100 Hz"
            )

        audio, bleed, prep = prepare_spill(audio, assets.reference, assets.preparation)
    if method == "leakage":
        if assets.reference is None:
            raise ValueError("Missing synchronized accompaniment")
        return remove_leakage(audio, assets.reference, p["preparation"])
    noise, details = cut_layer(audio, rate, method, p, assets.donors)
    if assets.preparation is not None:
        details = {"background": details, "preparation": prep}
    if method in ("bleed", "combined"):
        if assets.reference is None:
            raise ValueError("Missing synchronized accompaniment")
        rests = [tuple(row) for row in p["vocal_rests_s"]]
        _, background, bleed, fit = split_spill(
            audio, audio - grid(noise), assets.reference, rests
        )
        if method == "bleed":
            return bleed, None, fit
        noise = background
        details = {"background": details, "spill": fit}
    return noise, bleed, details


def restore(
    values: np.ndarray, rate: int, target: int, shape: tuple[int, ...]
) -> np.ndarray:
    layer = grid(resampled(values, rate, target)[: shape[0]])
    if layer.shape != shape or not np.isfinite(layer).all():
        raise ValueError("Invalid estimate")
    return layer


def denoise(  # noqa: C901
    audio: np.ndarray,
    rate: int,
    method: str = "steady",
    *,
    parameters: dict | None = None,
    inputs: Inputs | None = None,
) -> Layers:
    if type(rate) is not int or not MIN_RATE <= rate <= MAX_RATE:
        raise ValueError(f"Sample rate must be between {MIN_RATE} and {MAX_RATE}")
    signal = samples(audio)
    if len(signal) < MINIMUM_SECONDS * rate:
        raise ValueError("Full-track methods require at least four seconds")
    source = inputs or Inputs()
    params = settings(method, parameters, len(signal) / rate, rate)
    if "profile" in params:
        registry = FIXED_LINES if method == "fixed_lines" else STEADY_CUT
        if not isinstance(params["profile"], str) or params["profile"] not in registry:
            raise ValueError("Unsupported DSP profile")
    if params.get("mute_frames") and rate != RATE:
        raise ValueError("Frame instructions require 44100 Hz")
    if source.donors and method not in ("steady", "combined"):
        raise ValueError("Donors require steady or combined mode")
    requires = (
        method in ("bleed", "combined", "leakage") or source.preparation is not None
    )
    if requires != (source.reference is not None):
        raise ValueError(
            "Supply a reference only for leakage, bleed, combined or pre-cleaning"
        )
    target = rate if method == "hum50" and rate % MAINS_HZ == 0 else RATE
    if (source.preparation is not None or method == "leakage") and rate != target:
        raise ValueError("Reference preparation requires native 44100 Hz samples")
    assets = Inputs(
        reference_for(signal, source, rate, target) if requires else None,
        tuple(resampled(samples(x), rate, target) for x in source.donors),
        source.preparation,
    )
    layer, spill, details = run_method(
        resampled(signal, rate, target), method, params, assets, target
    )
    estimate = restore(layer, target, rate, signal.shape)
    bleed = restore(spill, target, rate, signal.shape) if spill is not None else None
    removed = estimate if bleed is None else estimate + bleed
    kept = signal - removed
    peak = float(np.max(np.abs(kept + removed - signal)))
    if not np.isfinite(peak) or peak > np.finfo(float).eps * max(
        1, float(np.abs(removed).max())
    ):
        raise ValueError("Layer recombination failed")
    details = dict(
        parameters=params,
        analysis_rate=target,
        device=str(tensors.DEVICE),
        exact_sum=peak == 0,
        maximum_sum_error=peak,
        analysis=details,
    )
    if np.ndim(audio) == 1:
        return Layers(
            estimate[:, 0], kept[:, 0], details, None if bleed is None else bleed[:, 0]
        )
    return Layers(estimate, kept, details, bleed)
