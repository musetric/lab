from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.denoise_audio import fit_spill_timing, spill_path, tensors
from musetric_toolkit.denoise_audio.fit_spill_filter import (
    SURE,
    comparisons,
    fit_filter,
)
from musetric_toolkit.denoise_audio.spill_levels_rests import RestLevels, inspect_rests

if TYPE_CHECKING:
    from collections.abc import Sequence

OCTAVES = slice(2, 7)
MIN_DB = -90
TIME_CHANNELS = 2
MIN_LOOKS = 4
MIN_SECONDS = 2
MIN_CONTROLS = 2
POWER_FLOOR = 1e-30


@dataclass(frozen=True)
class SpillLevels:
    voice: np.ndarray
    band: np.ndarray
    under: np.ndarray
    sung: np.ndarray
    rest_under: np.ndarray | None
    rests: RestLevels
    own: float
    strange: float
    pieces: int
    audible: np.ndarray


def by_second(power: torch.Tensor) -> np.ndarray:
    second = (
        torch.arange(power.shape[1], device=power.device)
        * spill_path.HOP
        // spill_path.RATE
    )
    rows = torch.zeros(spill_path.OCTAVES, power.shape[1], device=power.device)
    rows.index_add_(0, spill_path.OCTAVE, power.float())
    result = torch.zeros(spill_path.OCTAVES, int(second[-1]) + 1, device=power.device)
    return result.index_add_(1, second, rows).cpu().numpy()


def db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + 1e-16)


def mono(samples: np.ndarray) -> np.ndarray:
    if (
        not isinstance(samples, np.ndarray)
        or samples.ndim != TIME_CHANNELS
        or not len(samples)
        or samples.shape[1] not in (1, 2)
        or samples.dtype not in (np.float32, np.float64)
        or not np.isfinite(samples).all()
        or samples.min() < -1.0
        or samples.max() > 1.0
    ):
        raise ValueError(
            "Expected normalized float32/float64 mono or stereo audio"
            " shaped (frames, channels)"
        )
    return samples.mean(1).astype(np.float32)


def inputs(
    audio: np.ndarray,
    band: np.ndarray,
    delay: float | None,
    takes: Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    voice, backing = mono(audio), mono(band)
    if len(voice) != len(backing):
        raise ValueError("Voice and band must be synchronized and equally long")
    if delay is not None and (not np.isfinite(delay) or abs(delay) >= len(audio)):
        raise ValueError("Delay must be shorter than the recording")
    previous = 0.0
    for start, stop, lag in takes:
        if not (
            np.isfinite((start, stop, lag)).all()
            and previous <= start < stop
            and abs(lag) < len(audio)
        ):
            raise ValueError(
                "Expected ordered non-overlapping takes with finite delays"
            )
        previous = stop
    return voice, backing


def measure_rests(
    audio: np.ndarray,
    band: np.ndarray,
    *,
    delay_samples: float | None = None,
    takes: Sequence[Sequence[float]] = (),
    at: np.ndarray | None = None,
) -> RestLevels:
    voice, backing = inputs(audio, band, delay_samples, takes)
    if at is not None:
        at = np.asarray(at, dtype=float)
        if (
            at.ndim != TIME_CHANNELS
            or at.shape[1] != TIME_CHANNELS
            or not np.isfinite(at).all()
            or np.any(at[:, 0] < 0)
            or np.any(at[:, 1] > len(audio) / spill_path.RATE)
            or np.any(at[:, 1] <= at[:, 0])
        ):
            raise ValueError("Expected rest intervals inside the recording")
    return inspect_rests(voice, backing, delay_samples, takes, at).rests


def lines(samples: np.ndarray) -> torch.Tensor:
    sound = torch.as_tensor(samples, dtype=torch.float32)
    if len(sound) < spill_path.SIZE:
        sound = torch.nn.functional.pad(sound, (0, spill_path.SIZE - len(sound)))
    return spill_path.lines(sound)


def measured_lag(voice: np.ndarray, band: np.ndarray) -> int:
    lag, strength = fit_spill_timing.delay_peak(voice, band)
    return lag if strength > fit_spill_timing.MIN_PEAK else 0


def aligned(
    band: np.ndarray, frames: int, base: int, takes: Sequence[Sequence[float]]
) -> torch.Tensor:
    at = (np.arange(frames) * spill_path.HOP + spill_path.SIZE / 2) / spill_path.RATE
    delays = np.full(frames, base)
    for start, stop, lag in takes:
        delays[(at >= start) & (at < stop)] = round(lag)
    played = torch.empty(
        (band.shape[1], len(spill_path.HERTZ), frames), dtype=torch.complex64
    )
    for lag in np.unique(delays):
        indices = torch.as_tensor(delays == lag)
        for i, channel in enumerate(band.T):
            shifted = np.roll(channel, int(lag))
            if lag > 0:
                shifted[:lag] = 0
            elif lag < 0:
                shifted[lag:] = 0
            played[i, :, indices] = lines(shifted)[:, indices]
    return played


def fit_levels(heard: torch.Tensor, played: torch.Tensor, live: torch.Tensor) -> dict:
    fit = fit_filter(heard, played, live)
    _, chance = comparisons(fit, heard, played, live)
    return {
        "power": by_second(fit.spill.abs().square()),
        "band": by_second(played.abs().square().sum(0)),
        "chance": chance.cpu().numpy(),
    }


def proportions(power: np.ndarray) -> np.ndarray:
    return power / np.maximum(power.sum(1, keepdims=True), POWER_FLOOR)


def leakage_power(octave_fit: dict, seconds: int) -> np.ndarray:
    measured = np.asarray(octave_fit["power"], dtype=float)
    band = np.asarray(octave_fit["band"], dtype=float)
    controls = np.asarray(octave_fit["chance"], dtype=float)
    if (
        measured.shape != (spill_path.OCTAVES, seconds)
        or band.shape != measured.shape
        or controls.ndim != TIME_CHANNELS
        or controls.shape[1] != spill_path.OCTAVES
        or len(controls) < MIN_CONTROLS
        or any(
            np.any(t < 0) or not np.isfinite(t).all()
            for t in (measured, band, controls)
        )
    ):
        raise ValueError("Invalid octave power or moved-band controls")
    chance = controls.mean(0)
    spread = controls.std(0, ddof=1).clip(min=POWER_FLOOR)
    net = measured.sum(1) - chance
    certain = net > SURE * spread
    total = np.where(certain, net, np.maximum(net, 0) + SURE * spread)
    shape = np.where(certain[:, None], proportions(measured), proportions(band))
    power = shape * total[:, None]
    missed = proportions(band) * (chance + SURE * spread)[:, None]
    return np.where(certain[:, None], power + missed / 3, np.maximum(power, missed))[
        OCTAVES
    ]


def flags(
    voice: np.ndarray, band: np.ndarray, frames: int
) -> tuple[np.ndarray, np.ndarray]:
    level = db(voice.sum(0))
    threshold = np.percentile(level[level > level.max() - 60], 95) - 25
    sung = (level > threshold) & (level > MIN_DB)
    counts = np.bincount(np.arange(frames) * spill_path.HOP // spill_path.RATE)
    audible = (
        (level > MIN_DB)
        & (db(band.sum(0)) > MIN_DB)
        & (counts >= MIN_LOOKS)
        & (len(level) >= MIN_SECONDS)
    )
    return sung, audible


@torch.inference_mode()
def measure_spill(
    audio: np.ndarray,
    band: np.ndarray,
    *,
    delay_samples: float | None = None,
    takes: Sequence[Sequence[float]] = (),
    octave_fit: dict | None = None,
) -> SpillLevels:
    voice, backing = inputs(audio, band, delay_samples, takes)
    rests = inspect_rests(voice, backing, delay_samples, takes)
    with torch.device(tensors.DEVICE):
        heard = lines(voice)
        vocal_power = by_second(heard.abs().square())[OCTAVES]
        band_power = by_second(lines(backing).abs().square())[OCTAVES]
        sung, audible = flags(vocal_power, band_power, heard.shape[1])
        under = np.zeros_like(vocal_power, dtype=float)
        live = spill_path.honest(heard, [(a, b) for a, b in rests.closed])
        if not live.any():
            audible[:] = False
        if audible.any():
            if octave_fit is None:
                base = (
                    measured_lag(voice, backing)
                    if delay_samples is None
                    else round(delay_samples)
                )
                octave_fit = fit_levels(
                    heard, aligned(band, heard.shape[1], base, takes), live
                )
            estimate = leakage_power(octave_fit, len(sung))
            known = (estimate > POWER_FLOOR) & audible[None]
            under[known] = (db(vocal_power + 1e-14) - db(estimate))[known]
    source, reference = db(vocal_power), db(band_power)
    rest_under = (
        None
        if rests.gain is None
        else np.where(audible, source - reference - rests.gain[:, None], 0)
    )
    return SpillLevels(
        source,
        reference,
        under,
        sung,
        rest_under,
        rests.rests,
        rests.own,
        rests.strange,
        rests.pieces,
        audible,
    )
