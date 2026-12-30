# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRICT_DB = 50.0
SOFT_DB = 30.0
MARGIN_DB = 3.0
THIN_DB = 30.0
SILENT_DB = -120.0
MIN_RESTS = 5
MAX_WANDER_MS = 0.25
MAX_CREDIT = np.array([11.0, 19.0, 13.0, 10.0, 6.0])
BEAT_CREDIT = np.array([10.1, 12.1, 8.7, 3.8, 0.0])
OCTAVES = len(MAX_CREDIT)
SOFT = "soft by the band"
MEASURED = "by the measured level"


@dataclass(frozen=True)
class Assessment:
    kinds: list[str]
    before: np.ndarray
    after: np.ndarray
    stable: bool
    detected: bool
    excluded: np.ndarray
    original_rest_ok: np.ndarray

    def intervals(self) -> list[dict]:
        rows: list[dict] = []
        for second, kind in enumerate(self.kinds):
            if rows and rows[-1]["kind"] == kind:
                rows[-1]["end_s"] = second + 1
            else:
                rows.append(dict(start_s=second, end_s=second + 1, kind=kind))
        return rows


def matrix(
    value: list, shape: tuple[int, int], *, nullable: bool = False
) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != shape or np.isinf(a).any() or (not nullable and np.isnan(a).any()):
        raise ValueError("Invalid octave measurements")
    return np.where(np.isnan(a), np.inf, a)


def bounds(row: dict, seconds: int) -> tuple[np.ndarray, np.ndarray]:
    if not row:
        return np.full(seconds, np.inf), np.zeros(seconds, bool)
    at = np.asarray(row["at_s"], dtype=float).reshape(-1, 2)
    if (
        not np.isfinite(at).all()
        or (at[:, 0] < 0).any()
        or (at[:, 1] <= at[:, 0]).any()
    ):
        raise ValueError("Invalid rest times")
    shape = (7, len(at))
    power = matrix(row["band_power"], shape).astype(np.float32)
    if np.any(power < 0):
        raise ValueError("Invalid rest power")
    loud = 10 * np.log10(power + 1e-16) - 60.2
    margins = matrix(row["under_db"], shape).astype(np.float32) - MARGIN_DB
    margins += np.maximum(loud.max(axis=0) - THIN_DB - loud, 0)
    minima = np.where(loud > SILENT_DB, margins, np.inf).min(axis=0)
    level = np.full(seconds, np.inf)
    coverage = np.zeros(seconds)
    for (start, end), margin in zip(at, minima, strict=True):
        for t in range(int(start + 0.1), min(seconds, int(np.ceil(end - 0.1)))):
            level[t] = min(level[t], margin)
            coverage[t] += min(end, t + 1) - max(start, t)
    return level, coverage >= 0.7


def correction(fit: dict) -> tuple[bool, np.ndarray]:
    rests = fit.get("sure_rests", 0)
    stable = bool(
        fit.get("song_filter")
        and fit.get("wander_ms", np.inf) <= MAX_WANDER_MS
        and rests >= MIN_RESTS
        and fit["off_rests"] <= 0.1 * rests
    )
    if not stable:
        return False, np.zeros((OCTAVES, 1))
    kept = np.asarray(fit["kept"], dtype=float)
    taken = np.asarray(fit["taken"])
    remaining = np.asarray(fit["left_db"], dtype=float)
    if (
        any(a.shape != (OCTAVES,) for a in (kept, taken, remaining))
        or taken.dtype != bool
        or not np.isfinite(kept).all()
        or not np.isfinite(remaining).all()
    ):
        raise ValueError("Invalid filter diagnostics")
    predicted = 10 * np.log10(np.clip(1 - kept, 1e-3, 1))
    credit = np.where(taken, -np.maximum(predicted, remaining), 0)
    return True, np.minimum(credit, MAX_CREDIT)[:, None]


@dataclass(frozen=True)
class Levels:
    voice: np.ndarray
    band: np.ndarray

    def relative(self, distance: np.ndarray | float) -> np.ndarray:
        top = np.maximum(self.band, self.band.max(axis=0) - THIN_DB)
        leak = np.minimum(self.voice - distance, self.voice)
        return (
            np.where(self.band > SILENT_DB, top - leak, np.inf).min(axis=0) >= STRICT_DB
        )

    def rests(self, row: dict, distance: np.ndarray) -> np.ndarray:
        margin, covered = bounds(row, self.voice.shape[1])
        quiet = (self.voice.max(axis=0) < SILENT_DB) | self.relative(0)
        return ((margin >= STRICT_DB) & (covered | self.relative(distance))) | quiet


def exclusions(data: dict, sung: np.ndarray, bare: np.ndarray) -> np.ndarray:
    hand = np.zeros_like(sung)
    for start, end in data.get("previous_exclusions_s", []):
        if not 0 <= start < end:
            raise ValueError("Invalid exclusion")
        hand[int(start) : int(np.ceil(end))] = True
    return hand & ~(sung & (bare.min(axis=0) < STRICT_DB))


def measure_ceiling(
    data: dict, levels: Levels, shape: tuple[int, int], credit: np.ndarray, stable: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    bare = matrix(data["under_db"], shape, nullable=True)
    voice = bare - (0 if stable else MARGIN_DB)
    measured = data.get("rest_estimate")
    detected = bool(
        data.get("notes")
        or data.get("fit")
        or (measured and measured["own"] > 1.24 * measured["strange"])
    )
    known = detected or data.get("known", False)
    if measured:
        stop = min(shape[1], len(measured["under_db"][0]))
        rest = np.full(shape, -np.inf)
        rest[:, :stop] = matrix(measured["under_db"], (OCTAVES, stop)) - MARGIN_DB
        empty = not known and not data.get("blind") and measured["pieces"] >= MIN_RESTS
        voice = (np.maximum if empty else np.minimum)(voice, rest)
        bare = np.minimum(bare, rest)
    if data.get("strokes_db") is not None:
        voice = np.minimum(voice, matrix(data["strokes_db"], shape, nullable=True))
    before, after = voice, voice + credit
    beats = data.get("beats")
    if beats:
        peak = matrix(beats["under_db"], shape, nullable=True) - MARGIN_DB
        before = np.minimum(before, peak)
        after = np.minimum(
            after, peak + (BEAT_CREDIT[:, None] if beats["removed"] else 0)
        )
    if data.get("notes"):
        read = note_levels(data)
        ceiling = (
            levels.voice
            - levels.band
            - np.where(np.isnan(read), -np.inf, read)[:, None]
            - MARGIN_DB
        )
        before = np.minimum(before, ceiling)
        after = np.minimum(after, ceiling + credit)
    return before, after, bare, detected


def note_levels(data: dict) -> np.ndarray:
    read = np.asarray(data["notes"]["level_db"], dtype=float)
    if read.shape != (OCTAVES,) or np.isinf(read).any():
        raise ValueError("Invalid note measurements")
    return read


def measured_pass(
    data: dict, levels: Levels, after: np.ndarray, credit: np.ndarray, stable: bool
) -> np.ndarray:
    distance = after
    if data.get("notes"):
        read = note_levels(data)
        if np.isfinite(read).any():
            read = np.where(np.isnan(read), np.nanmax(read), read) + (
                0 if stable else MARGIN_DB
            )
            if read.max() > -STRICT_DB:
                return np.zeros(after.shape[1], bool)
            distance = np.minimum(
                after, levels.voice - levels.band - read[:, None] + credit
            )
    return (distance.min(axis=0) >= SOFT_DB) & levels.relative(distance)


def review_rests(
    data: dict, levels: Levels, sung: np.ndarray, ok: np.ndarray, known: bool
) -> list[str]:
    reasons = ["rest music" if known else "rest not known"] * len(sung)
    overrides = list(data.get("rest_overrides", []))
    if data.get("notes"):
        overrides.extend((t, t + 1, "music") for t in data["notes"]["near_seconds"])
    silent = levels.voice.max(axis=0) < SILENT_DB
    for start, end, reason in overrides:
        if not 0 <= start < end or reason not in ("music", "not known"):
            raise ValueError("Invalid rest review")
        for t in range(start, min(end, len(sung))):
            if not sung[t] and not silent[t]:
                ok[t] = False
                reasons[t] = "rest " + reason
    return [
        "rest good" if allow else why for allow, why in zip(ok, reasons, strict=True)
    ]


def assess(data: dict) -> Assessment:
    sung = np.asarray(data["sung"])
    if sung.ndim != 1 or sung.dtype != bool or not len(sung):
        raise ValueError("Expected a boolean per second")
    shape = (OCTAVES, len(sung))
    levels = Levels(
        matrix(data["voice_db"], shape).astype(np.float32),
        matrix(data["band_db"], shape).astype(np.float32),
    )
    stable, credit = correction(data.get("fit") or {})
    before, after, bare, detected = measure_ceiling(data, levels, shape, credit, stable)
    known = bool(detected or data.get("known"))
    excluded = exclusions(data, sung, bare)
    allowed = ~excluded & sung
    strict = allowed & (after.min(axis=0) >= STRICT_DB)
    kinds = np.full(len(sung), "out", dtype=object)
    kinds[strict] = "strict"
    if not data.get("blind") and not data.get("uncertain"):
        if not known and data.get("allow_soft"):
            soft = (before.min(axis=0) >= SOFT_DB) & levels.relative(before)
            kinds[allowed & ~strict & soft] = SOFT
        if detected and data.get("allow_measured"):
            passed = measured_pass(data, levels, after, credit, stable)
            kinds[allowed & ~strict & passed] = MEASURED
    original = levels.rests(data.get("rests", {}), before)
    current = (
        levels.rests(data["remaining_rests"], after)
        if data.get("remaining_rests") is not None
        else original.copy()
    )
    rest_kinds = np.asarray(review_rests(data, levels, sung, current, known))
    review_rests(data, levels, sung, original, known)
    kinds[~sung] = rest_kinds[~sung]
    if "audible" in data:
        audible = np.asarray(data["audible"])
        if audible.shape != sung.shape or audible.dtype != bool:
            raise ValueError("Expected an audibility flag per second")
        kinds[~audible & sung] = "out"
        kinds[~audible & ~sung & (levels.voice.max(axis=0) >= SILENT_DB)] = (
            "rest not known"
        )
    return Assessment(kinds.tolist(), before, after, stable, known, excluded, original)
