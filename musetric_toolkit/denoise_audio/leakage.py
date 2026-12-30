from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import diagnostic
from musetric_toolkit.denoise_audio.fit_spill import fit_spill
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.denoise_audio.prepare_spill import prepare_spill
from musetric_toolkit.denoise_audio.spill_levels import measure_rests, measure_spill
from musetric_toolkit.denoise_audio.spill_mask import assess

if TYPE_CHECKING:
    from musetric_toolkit.denoise_audio.spill_levels_rests import RestLevels


def rest_data(rests: RestLevels) -> dict:
    return dict(at_s=rests.at, band_power=rests.band, under_db=rests.under)


def inspect(
    audio: np.ndarray, band: np.ndarray, remainder: np.ndarray, report: dict
) -> dict:
    delay = report.get("delay_samples")
    takes = report.get("takes", ())
    levels = measure_spill(
        audio,
        band,
        delay_samples=delay,
        takes=takes,
        octave_fit=report.get("octave_fit"),
    )
    evidence = dict(
        sung=levels.sung,
        voice_db=levels.voice,
        band_db=levels.band,
        under_db=levels.under,
        rests=rest_data(levels.rests),
        audible=levels.audible,
        allow_soft=False,
        allow_measured=False,
    )
    if levels.rest_under is not None:
        evidence["rest_estimate"] = dict(
            own=levels.own,
            strange=levels.strange,
            pieces=levels.pieces,
            under_db=levels.rest_under,
        )
    if report["detected"]:
        evidence["fit"] = dict(song_filter=report.get("model") == "song")
        remaining = measure_rests(
            remainder, band, delay_samples=delay, takes=takes, at=levels.rests.at
        )
        evidence["remaining_rests"] = rest_data(remaining)
    if report["reason"] == "no_independent_signal":
        evidence["audible"] = np.zeros_like(levels.sung)
    return evidence


def remove_leakage(
    audio: np.ndarray, band: np.ndarray, preparation: dict | None
) -> tuple[np.ndarray, None, dict]:
    if preparation is None:
        preparation, report = fit_spill(audio, band)
    else:
        if not isinstance(preparation, dict):
            raise ValueError("Expected fitted preparation settings")
        report = dict(
            detected=True,
            reason="provided_filter",
            model=preparation.get("model"),
            delay_samples=preparation.get("base_samples"),
            takes=preparation.get("takes", []),
        )
    if preparation is not None:
        _, estimate, changes = prepare_spill(audio, band, preparation)
    else:
        estimate = np.zeros_like(audio)
        changes = {}
    evidence = inspect(audio, band, audio - estimate, report)
    mask = assess(evidence)
    spans = mask.intervals()
    for span in spans:
        span["start_sample"] = span["start_s"] * RATE
        span["end_sample"] = min(len(audio), span["end_s"] * RATE)
    details = dict(
        fit=report,
        preparation=preparation,
        adjustments=changes,
        evidence=evidence,
        intervals=spans,
        unclassified_tail_frames=len(audio) - spans[-1]["end_sample"],
        original_rest_ok=mask.original_rest_ok,
        before_db=mask.before,
        after_db=mask.after,
        seconds=len(mask.kinds),
        filter_applied=bool(np.any(estimate)),
        headphones_detected=mask.detected,
        review_required=True,
    )
    return estimate, None, diagnostic(details)
