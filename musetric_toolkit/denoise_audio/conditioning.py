from __future__ import annotations

from itertools import pairwise

import numpy as np

from musetric_toolkit.denoise_audio.cut_songs import given_to_the_noise
from musetric_toolkit.denoise_audio.editions.profiles import STEADY_CUT
from musetric_toolkit.denoise_audio.parameters import MINIMUM_REST, gain, interval


def borrowed(
    spec: dict | list[dict] | None, sources: tuple[np.ndarray, ...], rate: int
) -> np.ndarray | list[np.ndarray] | None:
    if spec is None and not sources:
        return None
    many = isinstance(spec, list)
    entries = spec if many else [spec]
    if not entries or len(entries) != len(sources):
        raise ValueError("Supply one donor recording per borrowed_rests entry")
    pieces = []
    for rule, signal in zip(entries, sources, strict=True):
        if not isinstance(rule, dict) or set(rule) - {"seconds", "gain_db"}:
            raise ValueError("A donor uses seconds and optional gain_db")
        amount = gain(rule.get("gain_db", 0))
        times = rule.get("seconds")
        if not isinstance(times, list) or not times:
            raise ValueError("Missing donor windows")
        for x in times:
            a, b, _ = interval(x, (2,), len(signal) / rate)
            pieces.append(signal[round(a * rate) : round(b * rate)] * amount)
    return pieces if many else np.concatenate(pieces)


def check_takes(params: dict, seconds: float, report: dict) -> None:
    edges = [0.0, *params["borders_s"], seconds]
    for (a, b), part in zip(pairwise(edges), report.get("parts", []), strict=False):
        if part["floor_known_s"] or any(a <= x < b for x in params["lines_alone_s"]):
            continue
        protected = sum(max(0, min(y, b) - max(a, x)) for x, y in params["untouched_s"])
        if protected < b - a - MINIMUM_REST:
            raise ValueError(f"Add a rest or protect the take at {a:g} to {b:g} s.")


def mute_ranges(audio: np.ndarray, spans: list) -> np.ndarray:
    if not spans:
        return audio
    result = audio.copy()
    last = 0
    for a, b in spans:
        if type(a) is not int or type(b) is not int or not last <= a < b <= len(audio):
            raise ValueError("Invalid or overlapping silent frame range")
        result[a:b] = 0
        last = b
    return result


def corrected_cut(
    audio: np.ndarray,
    rate: int,
    params: dict,
    donors: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, dict]:
    original = audio
    audio = mute_ranges(original, params["mute_frames"])
    steady_cut = STEADY_CUT[params["profile"]]
    reference = borrowed(params["borrowed_rests"], donors, rate)
    removed, report = steady_cut(
        audio,
        rate,
        sings=params["vocal"],
        rests_beside=reference,
        borders_s=tuple(params["borders_s"]),
        rests_s=tuple(tuple(x) for x in params["rests_s"]),
        lines_alone_s=tuple(params["lines_alone_s"]),
        named_hz=tuple(params["named_hz"]),
        stays_hz=tuple(tuple(x) for x in params["stays_hz"]),
    )
    check_takes(params, len(audio) / rate, report)
    for a, b in params["untouched_s"]:
        removed[round(a * rate) : round(b * rate)] = 0
    if params["given_s"]:
        removed = given_to_the_noise(removed, audio, rate, params["given_s"])
    if original is not audio:
        removed += original - audio
    return removed, report
