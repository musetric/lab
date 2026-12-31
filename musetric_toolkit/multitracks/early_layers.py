from __future__ import annotations

from itertools import pairwise

import numpy as np

from musetric_toolkit.denoise_audio import tensors
from musetric_toolkit.denoise_audio.editions.headphone_band_027ce0 import (
    band_in_the_voice,
)
from musetric_toolkit.denoise_audio.headphone_band import part_in_the_voice, traces
from musetric_toolkit.denoise_audio.parameters import RATE, SCALE, interval, number
from musetric_toolkit.stem_sources.clean.band_notes import led_by_the_band
from musetric_toolkit.stem_sources.clean.loop_return import Loop, Still, loop_return

FURTHEST_MS = 1000
KEYS = {
    "band_notes": {"model", "stretches_s", "late_ms"},
    "voice_band": {"model", "rests_s", "earlier_trial_id"},
    "loop_return": {"model", "start_s", "end_s", "turn_s", "sure", "most", "still"},
}
WITHOUT_BAND = {"loop_return"}


def spans(rows: list, seconds: float) -> list[tuple[float, float]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected the intervals of an early headphone layer")
    checked = [interval(row, (2,), seconds)[:2] for row in rows]
    if any(first[1] > second[0] for first, second in pairwise(checked)):
        raise ValueError("Expected disjoint intervals in order")
    return checked


def integers(sound: np.ndarray) -> np.ndarray:
    whole = np.rint(sound * SCALE)
    if not np.array_equal(whole, sound * SCALE):
        raise ValueError("An early headphone layer needs 24-bit samples")
    return whole.astype(np.int64)


def band_notes(
    recording: np.ndarray, band: np.ndarray, params: dict
) -> tuple[np.ndarray, dict]:
    late = number(params["late_ms"])
    if abs(late) > FURTHEST_MS:
        raise ValueError("The accompaniment is too far from the voice")
    device = str(tensors.DEVICE)
    leak, told = led_by_the_band(
        recording.T,
        spans(params["stretches_s"], len(recording) / RATE),
        band.T.astype(np.float32),
        [(0.0, np.inf, late / 1000)],
        "cpu:0" if device == "cpu" else device,
    )
    return np.round(leak.T * SCALE).astype(np.int64), told


def voice_band(
    recording: np.ndarray, band: np.ndarray, params: dict, earlier: np.ndarray
) -> tuple[np.ndarray, dict]:
    rests, device = spans(params["rests_s"], len(recording) / RATE), str(tensors.DEVICE)
    heard, kept, noise = (
        sound.T.astype(np.float32)
        for sound in (recording, recording - earlier, earlier)
    )
    leak, steps = band_in_the_voice(heard, band.T.astype(np.float32), rests, device)
    whole = np.round(leak.astype(np.float64) * SCALE).astype(np.int64)
    layer = np.empty_like(whole)
    for side, bled in enumerate(leak):
        within = bled
        if noise[side].any():
            within = part_in_the_voice(heard[side], kept[side], bled, device)
        left = traces((kept[side] - within)[None], bled[None], rests, device)[0]
        taken, inner = (
            np.round(sound.astype(np.float64) * SCALE).astype(np.int64)
            for sound in (within + left, within)
        )
        layer[side] = taken + whole[side] - inner
    ways = [dict(way=step.way, pace_ms=step.pace) for step in steps]
    return layer.T, dict(parts=ways)


def loop_layer(recording: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
    seconds = len(recording) / RATE
    names = ("start_s", "end_s", "turn_s", "sure", "most")
    start, end, turn, sure, most = (number(params[name]) for name in names)
    interval([start, end], (2,), seconds)
    if not 0 < turn < end - start or min(sure, most) <= 0:
        raise ValueError("Invalid turn of a loop")
    still = []
    for *place, hertz in params["still"]:
        first, last = interval(place, (2,), seconds)[:2]
        still.append(Still(first, last, tuple(number(h) for h in hertz)))
    loop = Loop(start, end, turn, sure, most, tuple(still))
    leak, told = loop_return(recording.T, loop)
    return np.round(leak.T * SCALE).astype(np.int64), told


def early_layer(
    recording: np.ndarray,
    band: np.ndarray | None,
    params: dict,
    earlier: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    model = params.get("model")
    if set(params) != KEYS.get(model):
        raise ValueError("Unknown or incomplete early headphone layer")
    if model in WITHOUT_BAND:
        layer, told = loop_layer(recording, params)
    elif band is None:
        raise ValueError("This headphone layer needs the accompaniment")
    elif model == "band_notes":
        layer, told = band_notes(recording, band, params)
    elif earlier is None:
        raise ValueError("This headphone layer needs the noise of an earlier trial")
    else:
        layer, told = voice_band(recording, band, params, earlier)
    return (integers(recording) - layer) / SCALE, dict(model=model, **told)
