from __future__ import annotations

import math
from itertools import pairwise

RATE = 44100
SCALE = 2**23
MINIMUM_SECONDS = 4
MINIMUM_REST = 0.12
SPILL_REST = 0.35
MAX_CHANNELS = 2
GAIN_COLUMNS = 2
DEFAULT_PROFILE = "576061002ec7396b"
HUM_PROFILE = "9d6b6d362887e0e2"
STEADY = {
    "profile": DEFAULT_PROFILE,
    "mute_frames": [],
    "vocal": True,
    "borders_s": [],
    "rests_s": [],
    "lines_alone_s": [],
    "named_hz": [],
    "stays_hz": [],
    "untouched_s": [],
    "given_s": [],
    "borrowed_rests": None,
}
DEFAULTS = {
    "leakage": {"preparation": None},
    "steady": STEADY,
    "floor": {"vocal": True},
    "fixed_lines": {
        "profile": HUM_PROFILE,
        "fit_hz": [],
        "refused_hz": [],
        "highest_hz": None,
    },
    "hum50": {},
    "bleed": {"vocal_rests_s": []},
    "combined": {**STEADY, "vocal_rests_s": []},
}


def number(x: object) -> float:
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite number")
    return float(x)


def coordinates(item: list, widths: tuple[int, ...]) -> list[float]:
    if not isinstance(item, (tuple, list)) or len(item) not in widths:
        raise ValueError(f"Expected one of these row lengths {widths}")
    return [number(x) for x in item]


def interval(
    row: list, width: tuple[int, ...], seconds: float
) -> tuple[float, float, list[float]]:
    a, b, *more = coordinates(row, width)
    if not 0 <= a < b <= seconds or round(a * RATE) >= round(b * RATE):
        raise ValueError(f"Interval outside audio or empty at analysis rate {row}")
    return a, b, more


def check_band(low: float, high: float, nyquist: float) -> None:
    if not 0 <= low < high <= nyquist:
        raise ValueError(f"Invalid frequency band {low} to {high} Hz")


def check_rests(rests: list, seconds: float) -> None:
    for place in rests:
        a, b, extra = interval(place, (2, 3, 4), seconds)
        if b - a < MINIMUM_REST - 1e-9:
            raise ValueError(f"Use at least {MINIMUM_REST} seconds of room sound")
        if extra and not 0 <= extra[0] < seconds:
            raise ValueError("Target take is outside recording")
        if len(extra) == GAIN_COLUMNS:
            gain(extra[1])


def gain(db: float) -> float:
    try:
        level = 10 ** (number(db) / 20)
    except OverflowError as error:
        raise ValueError("Gain exceeds the available range") from error
    if not math.isfinite(level) or not level:
        raise ValueError("Unrepresentable gain")
    return level


def check_steady(p: dict, seconds: float, nyquist: float) -> None:
    edges = [0, *map(number, p["borders_s"]), seconds]
    if any(round(a * RATE) >= round(b * RATE) for a, b in pairwise(edges)):
        raise ValueError("Take boundaries must increase within the recording")
    for x in p["lines_alone_s"]:
        if not 0 <= number(x) < seconds:
            raise ValueError("The marked take is outside the recording")
    check_rests(p["rests_s"], seconds)
    for span in p["untouched_s"]:
        interval(span, (2,), seconds)
    for span in p["given_s"]:
        a, b, band = interval(span, (2, 4), seconds)
        if band:
            check_band(*band, nyquist)
        if any(a < y and x < b for x, y in p["untouched_s"]):
            raise ValueError("Assigned and protected regions overlap")
    for pair in p["stays_hz"]:
        check_band(*coordinates(pair, (2,)), nyquist)


def check_hum(p: dict, nyquist: float) -> None:
    if not p["fit_hz"]:
        raise ValueError("Provide fit_hz for fixed_lines")
    highest = p["highest_hz"]
    if highest is not None and not 0 <= number(highest) < nyquist:
        raise ValueError("highest_hz lies outside the analysis range")
    if p["profile"] != HUM_PROFILE and (p["refused_hz"] or highest is not None):
        raise ValueError(f"Only {HUM_PROFILE} takes refused_hz and highest_hz")


def settings(method: str, params: dict | None, seconds: float, rate: int) -> dict:
    if method not in DEFAULTS:
        raise ValueError(f"Unknown method {method}")
    if params is not None and not isinstance(params, dict):
        raise ValueError("Parameters must be a JSON object")
    defaults = DEFAULTS[method]
    if extra := set(params or {}) - defaults.keys():
        raise ValueError(f"Unknown settings for {method} {sorted(extra)}")
    p = defaults.copy()
    p.update(params or {})
    if type(p.get("vocal", True)) is not bool:
        raise ValueError("vocal must be a boolean")
    for key, val in defaults.items():
        if isinstance(val, list):
            if not isinstance(p[key], (list, tuple)):
                raise ValueError(f"{key} must be a list")
            p[key] = list(p[key])
    check_ranges(method, p, seconds, rate)
    return p


def check_ranges(method: str, p: dict, seconds: float, rate: int) -> None:
    nyquist = min(RATE, rate) / 2
    if method == "fixed_lines":
        check_hum(p, nyquist)
    for hz in p.get("fit_hz", []) + p.get("refused_hz", []) + p.get("named_hz", []):
        if not 0 < number(hz) < nyquist:
            raise ValueError("Frequency outside analysis range")
    if method in ("steady", "combined"):
        check_steady(p, seconds, nyquist)
    if "vocal_rests_s" in p:
        if not p["vocal_rests_s"]:
            raise ValueError("Reference fitting requires vocal_rests_s")
        for row in p["vocal_rests_s"]:
            a, b, _ = interval(row, (2,), seconds)
            if b - a <= SPILL_REST:
                raise ValueError(f"Use pauses longer than {SPILL_REST} seconds")
