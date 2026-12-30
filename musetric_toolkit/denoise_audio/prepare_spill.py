# ruff: noqa: PLR2004
from __future__ import annotations

import numpy as np
import torch

from musetric_toolkit.denoise_audio import (
    headphone_band,
    spill_path,
    spill_rests,
    tensors,
)
from musetric_toolkit.denoise_audio.headphone_band import FULL, RATE
from musetric_toolkit.denoise_audio.parameters import interval, number
from musetric_toolkit.denoise_audio.spill import _samples

FADE = round(0.06 * RATE)
MANUAL_FADE = round(0.03 * RATE)
GATE_HZ = 50
LOWEST_DB = -115
REST_BELOW_DB = 42
MARGIN_S = 0.04
MIN_GATE_FRAMES = 20
MIN_ERROR = 0.03
STEREO = 2
MANUAL_KEYS = {"start", "end", "delay_ms", "low_hz", "bins_per_octave"}
PATH_KEYS = {
    "base_samples",
    "takes",
    "response",
    "share",
    "lag_s",
    "hum_hz",
    "kept",
    "taken",
    "correct_octaves",
}
TICK_KEYS = {
    "first_s",
    "beat_s",
    "bar",
    "rests",
    "beat_indices",
    "observations_s",
    "rest_ids",
    "delay_indices",
    "active_thirds",
    "render_from",
    "render_to",
}


def check_spans(spans: list, seconds: float) -> None:
    if not isinstance(spans, list):
        raise ValueError("Expected a list of intervals")
    last = 0.0
    for span in spans:
        start, end, _ = interval(span, (2,), seconds)
        if start < last:
            raise ValueError("Spill intervals must be disjoint and in order")
        last = end


def check_manual(row: dict, seconds: float) -> None:
    if not isinstance(row, dict) or set(row) != MANUAL_KEYS:
        raise ValueError("Invalid manual spill parameters")
    start, end, _ = interval([row["start"], row["end"]], (2,), seconds)
    if not (
        0.4 <= end - start <= 10
        and 100 <= number(row["low_hz"]) <= 1000
        and abs(number(row["delay_ms"])) <= 1000
        and type(row["bins_per_octave"]) is int
        and row["bins_per_octave"] in {1, 2, 3, 6}
    ):
        raise ValueError("Manual spill parameters are out of range")


def check_take_delays(params: dict, seconds: float) -> None:
    base = params["base_samples"]
    if type(base) is not int or abs(base) > RATE:
        raise ValueError("Expected a delay in samples within one second")
    last = 0.0
    if not isinstance(params["takes"], list):
        raise ValueError("Expected a list of timed delays")
    for take in params["takes"]:
        start, end, _ = interval(take, (3,), seconds)
        if start != last or type(take[2]) is not int or abs(take[2]) > RATE:
            raise ValueError("Invalid delay or gap between takes")
        last = end
    if last != seconds:
        raise ValueError("The delays do not cover the recording")


def check_path(params: dict, frames: int, channels: int) -> None:
    check_take_delays(params, frames / RATE)
    count = 1 + (frames - spill_path.SIZE) // spill_path.HOP
    pieces = max(1, round(count * spill_path.HOP / RATE / spill_path.PIECE_S))
    for name, size, lower, upper in (
        ("share", spill_path.GROUPS, 0, 1),
        ("kept", spill_path.OCTAVES, 0, 1),
        ("lag_s", pieces, -0.001, 0.001),
    ):
        values = params[name]
        if (
            not isinstance(values, list)
            or len(values) != size
            or any(not lower <= number(x) <= upper for x in values)
        ):
            raise ValueError(f"Invalid filter parameter {name}")
    if not (
        type(params["correct_octaves"]) is bool
        and isinstance(params["taken"], list)
        and len(params["taken"]) == spill_path.OCTAVES
        and all(type(x) is bool for x in params["taken"])
        and isinstance(params["hum_hz"], list)
        and all(0 < number(x) < 1000 for x in params["hum_hz"])
    ):
        raise ValueError("Invalid spill octave selection or hum frequencies")
    response = np.asarray(params["response"])
    if not (
        response.shape in ((spill_path.GROUPS, 1, 2), (spill_path.GROUPS, channels, 2))
        and response.dtype.kind in "fiu"
        and np.isfinite(response).all()
        and np.max(np.abs(response)) <= FULL
    ):
        raise ValueError("Expected a finite complex gain per band and channel")


def check_metronome(data: dict, frames: int) -> None:
    if not isinstance(data, dict) or set(data) != TICK_KEYS:
        raise ValueError("Invalid metronome parameters")
    check_spans(data["rests"], frames / RATE)
    if any(b - a < 0.1 for a, b in data["rests"]):
        raise ValueError("Metronome rest is too short")
    spill_rests.check_ticks(data, frames)


def model_parameters(params: dict) -> dict:
    if not isinstance(params, dict) or not isinstance(params.get("model"), str):
        raise ValueError("Expected a spill preparation model")
    before = params.get("before_gain", False)
    if type(before) is not bool:
        raise ValueError("Expected a boolean for before_gain")
    if before and (
        params.get("rests_only")
        or "manual_correction" in params
        or "metronome" in params
    ):
        raise ValueError("Corrections require the gain stage")
    return {k: v for k, v in params.items() if k != "before_gain"}


def check_preparation(params: dict, frames: int, channels: int) -> None:
    params = model_parameters(params)
    model = params["model"]
    if model == "manual":
        check_manual({k: v for k, v in params.items() if k != "model"}, frames / RATE)
        return
    if model not in ("song", "rests"):
        raise ValueError("Unknown spill preparation model")
    keys = {"model", "gated_s", "rests_only"}
    additions = set(params) & {"metronome", "manual_correction"}
    if len(additions) > 1 or (additions and model != "song"):
        raise ValueError("Only one additional correction can follow a song fit")
    if model == "song":
        keys.update(PATH_KEYS)
    if set(params) != keys | additions or type(params["rests_only"]) is not bool:
        raise ValueError("Incomplete or unknown spill preparation parameters")
    check_spans(params["gated_s"], frames / RATE)
    if model == "song":
        check_path(params, frames, channels)
    if "manual_correction" in additions:
        check_manual(params["manual_correction"], frames / RATE)
    if "metronome" in additions:
        check_metronome(params["metronome"], frames)


def quiet(audio: np.ndarray) -> list[tuple[float, float]]:
    frame = RATE // GATE_HZ
    samples = audio[: len(audio) // frame * frame].reshape(-1, frame)
    power = 10 * np.log10((samples**2).mean(1) + 1e-20)
    top = np.sort(power)[-150:].mean()
    inside = (power < top - REST_BELOW_DB) & (power > LOWEST_DB)
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
    return [
        (round(a / GATE_HZ + MARGIN_S, 2), round(b / GATE_HZ - MARGIN_S, 2))
        for a, b in zip(edges[::2], edges[1::2], strict=True)
        if b - a >= MIN_GATE_FRAMES
    ]


def in_rests(layer: np.ndarray, rests: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(layer))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(FADE) + 0.5) / FADE)
    for start, end in rests:
        first, last = int(start * RATE), int(end * RATE)
        mask[first:last] = 1
        mask[first : first + FADE], mask[last - FADE : last] = ramp, ramp[::-1]
    return np.rint(layer * mask).astype(np.int64)


def fade_manual(layer: np.ndarray) -> np.ndarray:
    audible = np.flatnonzero(layer)
    if not len(audible) or audible[-1] - audible[0] + 1 < 2 * MANUAL_FADE:
        raise ValueError("The manual fit left too few samples to fade")
    first, last = audible[0], audible[-1] + 1
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(MANUAL_FADE) + 0.5) / MANUAL_FADE)
    layer[first : first + MANUAL_FADE] = np.rint(
        layer[first : first + MANUAL_FADE] * ramp
    )
    layer[last - MANUAL_FADE : last] = np.rint(
        layer[last - MANUAL_FADE : last] * ramp[::-1]
    )
    return layer


def adjusted(
    mono: np.ndarray,
    layer: np.ndarray,
    rests: list[tuple[float, float]],
    params: dict,
) -> tuple[np.ndarray, dict]:
    line, widths = spill_rests.gains(mono, layer / FULL, rests, params["gated_s"])
    current = layer[None] / FULL
    if line:
        current = spill_rests.applied(current, line, rests)
    changed, wrong = spill_rests.tone_by_tone(mono, current, rests)
    if line or wrong >= MIN_ERROR:
        layer = np.rint(changed[0] * FULL).astype(np.int64)
    if params["rests_only"]:
        layer = in_rests(layer, rests)
    return layer, dict(widths=widths, corrections=len(line), partials_wrong=wrong)


def estimate(
    mono: np.ndarray,
    played: np.ndarray,
    rests: list[tuple[float, float]],
    params: dict,
) -> np.ndarray:
    voice = tensors.tensor(mono)
    if params["model"] == "song":
        channels = len(params["response"][0])
        if channels not in (1, len(played)):
            raise ValueError("Spill filter does not match the accompaniment")
        song = (
            spill_path.pathway(voice, tensors.tensor(played[:channels]), params)
            .cpu()
            .numpy()
        )
    else:
        song = np.zeros_like(mono)
    reference = played if len(played) == STEREO else np.repeat(played, STEREO, 0)
    try:
        leak, fits = headphone_band.band_in_the_voice(
            (mono - song)[None], reference, rests, str(tensors.DEVICE), soft_edges=True
        )
    except ValueError as error:
        if params["model"] == "song" and str(error) == "too few rests to learn from":
            return song
        raise
    del fits
    return spill_path.standing(voice, tensors.tensor(song + leak[0])).cpu().numpy()


def prepare_spill(
    audio: np.ndarray,
    band: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    recording = _samples(audio, "Recording")
    played = _samples(band, "Accompaniment").astype(np.float32) / FULL
    if played.shape[1] != len(audio):
        raise ValueError("Align the accompaniment before estimating spill")
    check_preparation(params, len(audio), len(played))
    mono = recording.mean(0) / FULL
    rests = quiet(mono.astype(np.float32))
    with torch.inference_mode(), torch.device(tensors.DEVICE):
        if params["model"] == "manual":
            layer = spill_path.manual(mono, played, params)
        else:
            layer = estimate(mono.astype(np.float32), played, rests, params)
    if not np.isfinite(layer).all():
        raise ValueError("Invalid spill fit")
    removed = np.rint(layer.astype(np.float64) * FULL).astype(np.int64)
    details = dict(model=params["model"], rests=rests)
    if params.get("before_gain", False):
        details["before_gain"] = True
    elif params["model"] != "manual":
        removed, changes = adjusted(mono, removed, rests, params)
        details.update(changes)
    else:
        removed = fade_manual(removed)
    if "manual_correction" in params or "metronome" in params:
        with torch.inference_mode(), torch.device(tensors.DEVICE):
            residual = mono - removed / FULL
            if "manual_correction" in params:
                extra = spill_path.manual(residual, played, params["manual_correction"])
                details["correction"] = "manual"
            else:
                clicks = spill_rests.metronome(residual, params["metronome"])
                extra = (
                    spill_path.standing(
                        tensors.tensor(residual.astype(np.float32)),
                        tensors.tensor(clicks.astype(np.float32)),
                    )
                    .cpu()
                    .numpy()
                )
                details["correction"] = "metronome"
        if not np.isfinite(extra).all():
            raise ValueError("Invalid spill correction")
        removed += np.rint(extra.astype(np.float64) * FULL).astype(np.int64)
    kept = recording - removed
    if min(kept.min(), removed.min()) < -FULL or max(kept.max(), removed.max()) >= FULL:
        raise ValueError("Prepared spill layers exceed the 24-bit range")
    spill = np.broadcast_to(removed[:, None], audio.shape)
    return kept.T / FULL, spill / FULL, details
