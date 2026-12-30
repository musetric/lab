# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from functools import cache, wraps
from hashlib import sha1
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal.windows import blackmanharris

from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Callable

BANDS = (200, 400, 800, 1600, 3200, 6400, 12000)
WINDOWS = (2048, 4096, 8192)
PIECE_SECONDS = 12.0
FLOOR = 1e-20
KEPT_BYTES = 300000000
NEAREST = (0, -1, 1, -2, 2)
RING_STANDS = 18.0
RING_RECORDING = 12.0
RING_BESIDE = -35.0
RING_LEVEL = -80.0
RING_SECONDS = 0.045
RISE = 5.0
RISE_BANDS = 2
RISE_SECONDS = 0.08
FLOOR_BANDS = (150, 600, 2000, 6000, 12000)
FLOOR_ABOVE = 7.0
FLOOR_SECONDS = 0.1
GATE_DROP = 15.0
GATE_ALIKE = 6.0
MUTED = -90.0
LINE_STANDS = 4.0
LINE_SURE = 2.6
LINE_ALONE = 5.0
LINE_TOGETHER = 3
LINE_APART = 0.1
LINE_SECONDS = 0.12
LINE_TOP = 16000
STANDING = 6.0
ALWAYS = 8.0
CLEAR = 9.0
STILL = 4.0
MOVED = 10.0
MOVED_ALONE = 10.0
MOVED_LEVEL = -90.0
MOVED_SECONDS = 0.1
AUDIBLE = -95.0
HUM_FROM = 60.0
HUM_CLEAR = 12.0
HUM_GONE = 0.03
HUM_LEFT = 0.1
HUM_EVEN = 3.0
HUM_ACROSS = 0.5
HUM_SECONDS = 0.15
GLIDE_STEEP = 8000.0
GLIDE_SLOPES = 25
GLIDE_STANDS = 3.5
GLIDE_SURE = 6.5
GLIDE_SECONDS = 0.15
GLIDE_MOVES = 150
SWELL_STANDS = 7.0
SWELL_OVER = 3.0
SWELL_WANDERS = 6.0
SWELL_HIDDEN = 6.0
SWELL_SMOOTH = 0.3
SWELL_SECONDS = 0.15
SWELL_REST = 1.0
SWELL_BARE = 6.0
SWELL_NEAR = 1.5
SWELL_ENOUGH = 0.15
SWELL_KIN = 2
SWELL_ALIKE = 2.0
SWELL_UNSURE = "hum louder than in the rests, and nothing beside tells why"
TONE_WINDOW = 0.65
TONE_STEP = 0.08
TONE_SECONDS = 0.24
TONE_FROM = 90.0
TONE_TOP = 9000.0
TONE_WIDE = 5
TONE_SHARE = 0.45
TONE_TIMES = 1.5
TONE_SWING = 8.0
TONE_HIDDEN = 6.0
TONE_USUAL = 0.5
BELOW_FROM = 35.0
BELOW_SHARE = 0.5
BELOW_TOP = 150.0
BELOW_WIDE = 15.0
BELOW_STROKE = 5.0
BELOW_ROOM = 30.0
BELOW_LEVEL = -80.0
BELOW_SECONDS = 0.1
BELOW_KNOWN = 0.5
RANGES = (60, 150, 350, 700, 1500, 3000, 6000, 12000)
OTHER = 10.0
OTHER_LEVEL = -70.0
OTHER_SECONDS = 0.05
SURGE = 7.0
COVER = 10.0
COVER_RANGES = 2
FOLLOW_LIKENESS = 0.4
FOLLOW_LOUDER = 2.0
FOLLOW_BANDS = 3
WORST = 3
KINDS = {
    "ringing": "seconds of lines",
    "standing line that moves": "seconds of lines",
    "hum left beside a note": "seconds of lines",
    "rumble left below the notes": "seconds",
    "rise in a rest": "seconds",
    "over the floor": "dB over the quietest place",
    "note in the noise": "seconds of lines",
    "gliding line in the noise": "seconds of lines",
    "noise turns into a tone": "seconds of lines",
    "hum swells under the voice": "seconds of lines",
    "noise follows the voice": "dB louder under the singing",
    "noise left under the singing": "dB lower under the singing",
    "holes": "% of cells, 200 to 1600 Hz",
}
OTHERWISE = {
    "room noise is back": False,
    "a sound is gone": False,
    "taken beside a sound": False,
    "a sound is back": True,
    "room noise is gone": True,
}
NO_WORSE = ("rumble left below the notes",)
ALIKE = {
    "ringing": 0.1,
    "standing line that moves": 0.2,
    "hum left beside a note": 0.2,
    "rumble left below the notes": 0.5,
    "rise in a rest": 0.1,
    "over the floor": 1.5,
    "note in the noise": 0.3,
    "gliding line in the noise": 0.2,
    "noise turns into a tone": 0.2,
    "hum swells under the voice": 0.3,
    "noise follows the voice": FOLLOW_LOUDER,
    "noise left under the singing": FOLLOW_LOUDER,
    "holes": 2.0,
}


@dataclass
class Fault:
    kind: str
    start: float
    end: float
    hertz: list[int]
    size: float
    level: float


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, FLOOR))


KEPT: OrderedDict[tuple, np.ndarray] = OrderedDict()


def once(reading: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:

    @wraps(reading)
    def read(sound: np.ndarray, *how: float) -> np.ndarray:
        key = (
            reading.__name__,
            sha1(np.ascontiguousarray(sound)).digest(),  # noqa: S324
            *how,
        )
        if key in KEPT:
            KEPT.move_to_end(key)
            return KEPT[key]
        answer = reading(sound, *how)
        answer.setflags(write=False)
        KEPT[key] = answer
        while len(KEPT) > 1 and sum(held.nbytes for held in KEPT.values()) > KEPT_BYTES:
            KEPT.popitem(last=False)
        return answer

    return read


@once
def spectrum(sound: np.ndarray, window: int, hop: int) -> np.ndarray:
    shape = np.hanning(window + 1)[:-1]
    padded = np.pad(sound, window // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::hop]
    return np.abs(np.fft.rfft(frames * shape, axis=1)) ** 2 / (shape**2).sum()


def loudest(sound: np.ndarray) -> float:
    return float(np.percentile(decibels(spectrum(sound, 4096, 2048).sum(1)), 95))


def spans(marked: np.ndarray, step: float, least: float) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, marked.astype(int), 0]))
    pairs = zip(edges[::2], edges[1::2], strict=True)
    return [(int(a), int(b)) for a, b in pairs if (b - a) * step >= least]


def tracks(hit: np.ndarray, step: float, least: float) -> list[np.ndarray]:
    going: list[list[tuple[int, int]]] = []
    done: list[list[tuple[int, int]]] = []
    for frame, row in enumerate(hit):
        free = set(np.flatnonzero(row).tolist())
        kept = []
        for track in going:
            last_frame, last_bin = track[-1]
            best = next((last_bin + s for s in NEAREST if last_bin + s in free), None)
            if best is not None:
                free.remove(best)
                track.append((frame, best))
                kept.append(track)
            elif frame - last_frame <= 2:
                kept.append(track)
            else:
                done.append(track)
        going = kept + [[(frame, b)] for b in sorted(free)]
    long = [t for t in done + going if (t[-1][0] - t[0][0] + 1) * step >= least]
    return [np.array(track) for track in long]


def sounding(recording: np.ndarray, rate: int, hop: int, count: int) -> np.ndarray:
    moves = (np.diff(recording, prepend=0.0) != 0).astype(float)
    share = uniform_filter1d(moves, int(0.05 * rate))
    at = np.minimum(np.arange(count) * hop, len(share) - 1)
    return uniform_filter1d((share[at] > 0.5).astype(float), 7) > 0.99


@once
def sung(
    cleaned: np.ndarray, rate: int, top: float, step: float, count: int
) -> np.ndarray:
    window, hop = (4096, 512)
    level = decibels(spectrum(cleaned, window, hop))
    hertz = np.fft.rfftfreq(window, 1 / rate)
    reach = 2 * round(60 / hertz[1]) + 1
    peak = level >= maximum_filter1d(level, reach, axis=1)
    stands = level + maximum_filter1d(-level, reach, axis=1)
    counted = peak & (level > top - 60) & (stands > 18) & (hertz > 90) & (hertz < 3500)
    share = uniform_filter1d((counted.sum(1) >= 3).astype(float), 5)
    return np.interp(np.arange(count) * step, np.arange(len(share)) * hop / rate, share)


def side_level(level: np.ndarray, near: int, far: int) -> np.ndarray:
    ring = np.pad(level, ((0, 0), (far, far)), mode="wrap")
    shifts = [*range(-far, -near + 1, 2), *range(near, far + 1, 2)]
    beside = np.stack([ring[:, far - s : far - s + level.shape[1]] for s in shifts], -1)
    return np.median(beside, -1, overwrite_input=True)


def ringing(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (4096, 512)
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    before = decibels(uniform_filter1d(spectrum(recording, window, hop), 3, axis=0))
    after = decibels(uniform_filter1d(spectrum(cleaned, window, hop), 3, axis=0))
    far = round(120 / hertz[1])
    stood = maximum_filter1d(before - side_level(before, 4, far), 5, axis=1)
    hit = (after >= maximum_filter1d(after, 5, axis=1)) & (after > top + RING_LEVEL - 8)
    hit &= (after - side_level(after, 4, far) > RING_STANDS) & (stood < RING_RECORDING)
    hit &= (hertz > 200) & (hertz < 14000)
    voiced = maximum_filter1d(
        sung(cleaned, rate, top, step, len(hit)), window // hop + 1
    )
    around = np.r_[-14:-5, 6:15]
    faults = []
    for track in tracks(hit, step, RING_SECONDS):
        frames, bins = track.T
        beside = np.clip(bins[:, None] + around, 0, len(hertz) - 1)
        rows = frames[:, None]
        cut = np.median(after[rows, beside], 1) - np.median(before[rows, beside], 1)
        level = float(after[frames, bins].max() - top)
        alone = (voiced[frames] < 0.5).sum() * step
        if cut.mean() > RING_BESIDE or level < RING_LEVEL or alone < RING_SECONDS:
            continue
        start, end = (frames[0] * step, (frames[-1] + 1) * step)
        pitch = [int(hertz[int(np.median(bins))])]
        faults.append(Fault("ringing", start, end, pitch, float(-cut.mean()), level))
    return faults


def band_levels(
    sound: np.ndarray,
    rate: int,
    bands: tuple[int, ...],
    window: int,
    hop: int,
    smooth: int,
) -> np.ndarray:
    power = spectrum(sound, window, hop)
    hertz = np.fft.rfftfreq(window, 1 / rate)
    edges = itertools.pairwise(bands)
    rows = [power[:, (hertz >= low) & (hertz < high)].sum(1) for low, high in edges]
    return decibels(uniform_filter1d(np.array(rows), smooth, axis=1))


def rises(
    recording: np.ndarray, cleaned: np.ndarray, noise: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (1024, 441)
    step = hop / rate
    levels = band_levels(noise, rate, BANDS, window, hop, 8)
    alive = sounding(recording, rate, hop, levels.shape[1])
    if alive.sum() * step < 1:
        return []
    above = levels - np.median(levels[:, alive], axis=1)[:, None]
    quiet = sung(cleaned, rate, top, step, levels.shape[1]) < 0.5
    risen = ((above > RISE).sum(0) >= RISE_BANDS) & alive & quiet
    faults = []
    for a, b in spans(risen, step, RISE_SECONDS):
        most = above[:, a:b].max(1)
        where = [BANDS[i] for i in np.flatnonzero(most > RISE)]
        level = float(levels[:, a:b].max() - top)
        faults.append(
            Fault("rise in a rest", a * step, b * step, where, float(most.max()), level)
        )
    return faults


def quietest(recording: np.ndarray, rate: int) -> np.ndarray | None:
    window, hop = (1024, 441)
    levels = band_levels(recording, rate, FLOOR_BANDS, window, hop, 3)
    alive = sounding(recording, rate, hop, levels.shape[1])
    alive &= decibels((10 ** (levels / 10)).sum(0)) > MUTED
    if alive.sum() * hop / rate < 1:
        return None
    usual = np.percentile(levels[:, alive], 20, axis=1)[:, None]
    fall = usual - levels
    gated = (fall.min(0) > GATE_DROP) & (np.ptp(fall, axis=0) < GATE_ALIKE)
    kept = alive & ~(maximum_filter1d(gated.astype(int), 11) > 0)
    return levels[:, kept].min(1) if kept.any() else None


def over_floor(
    recording: np.ndarray,
    cleaned: np.ndarray,
    noise: np.ndarray,
    rate: int,
    top: float,
    floor: np.ndarray | None,
) -> tuple[list[Fault], np.ndarray | None]:
    window, hop = (1024, 441)
    step = hop / rate
    levels = band_levels(noise, rate, FLOOR_BANDS, window, hop, 3)
    rest = sounding(recording, rate, hop, levels.shape[1])
    rest &= sung(cleaned, rate, top, step, levels.shape[1]) < 0.5
    if floor is None or not rest.any():
        return ([], None)
    faults = []
    for a, b in spans(rest, step, FLOOR_SECONDS):
        above = np.median(levels[:, a:b], axis=1) - floor
        size = float(np.median(above))
        if size < FLOOR_ABOVE:
            continue
        where = [FLOOR_BANDS[i] for i in np.flatnonzero(above > FLOOR_ABOVE)]
        level = float(np.median(levels[:, a:b], axis=1).max() - top)
        faults.append(Fault("over the floor", a * step, b * step, where, size, level))
    return (faults, np.median(levels[:, rest], axis=1) - floor)


def standing_bins(
    recording: np.ndarray, rate: int, window: int, clear: float
) -> tuple[np.ndarray, np.ndarray]:
    hop = window // 4
    power = spectrum(recording, window, hop)
    alive = sounding(recording, rate, hop, len(power))
    if alive.sum() < 8:
        nothing = np.zeros(power.shape[1])
        return (nothing > 0, nothing)
    loud = decibels(power.sum(1))
    quiet = alive & (loud <= np.percentile(loud[alive], 20))
    usual = decibels(np.median(power[quiet], axis=0))
    slow = decibels(uniform_filter1d(power, max(1, round(0.2 * rate / hop)), axis=0))
    always = np.percentile(slow[alive], 5, axis=0) > usual - ALWAYS
    far = max(6, round(150 / (rate / window)))
    return ((usual - side_level(usual[None], 3, far)[0] > clear) & always, usual)


def standing_lines(recording: np.ndarray, rate: int, window: int) -> np.ndarray:
    marked, _ = standing_bins(recording, rate, window, STANDING)
    return maximum_filter1d(marked.astype(int), 9) > 0


def moving_lines(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (8192, 512)
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    marked, usual = standing_bins(recording, rate, window, CLEAR)
    peak = usual >= maximum_filter1d(usual, 9)
    lines = np.flatnonzero(marked & peak & (hertz > 90))
    before, after = (
        uniform_filter1d(spectrum(sound, window, hop), 5, axis=0)
        for sound in (recording, cleaned)
    )
    faults = []
    for line in lines[(lines > 24) & (lines < len(hertz) - 24)]:
        near = slice(line - 1, line + 2)
        stands = decibels(before[:, near].max(1)) - top
        left = decibels(after[:, near].max(1)) - top
        beside = np.r_[line - 24 : line - 7, line + 8 : line + 25]
        alone = left - decibels(np.median(after[:, beside], axis=1)) + top
        clear = stands - decibels(np.median(before[:, beside], axis=1)) + top > STANDING
        still = clear & (
            np.abs(uniform_filter1d(stands, 5) - (usual[line] - top)) < STILL
        )
        if still.sum() * step < 1:
            continue
        own = float(np.percentile(left[still], 25))
        own_peak = after[:, near].max(1) >= after[:, line - 6 : line + 7].max(1)
        up = still & own_peak & (alone > MOVED_ALONE)
        up &= left > max(own + MOVED, MOVED_LEVEL)
        for a, b in spans(up, step, MOVED_SECONDS):
            size, level = (float((left[a:b] - own).max()), float(left[a:b].max()))
            pitch = [int(hertz[line])]
            faults.append(
                Fault(
                    "standing line that moves", a * step, b * step, pitch, size, level
                )
            )
    return faults


def waves_at(sound: np.ndarray, window: int, hop: int, bins: np.ndarray) -> np.ndarray:
    shape = np.hanning(window + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(sound, window // 2), window
    )[::hop]
    turning = np.exp(-2j * np.pi * np.outer(np.arange(window), bins) / window)
    return frames * shape @ turning / np.sqrt((shape**2).sum())


def left_beside(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (8192, 512)
    step = hop / rate
    marked, usual = standing_bins(recording, rate, window, HUM_CLEAR)
    hertz = np.fft.rfftfreq(window, 1 / rate)
    peak = usual >= maximum_filter1d(usual, 9)
    bins = np.flatnonzero(marked & peak & (hertz > HUM_FROM) & (hertz < LINE_TOP))
    if not len(bins):
        return []
    before, after = (
        waves_at(sound, window, hop, bins) for sound in (recording, cleaned)
    )
    alive = sounding(recording, rate, hop, len(before))
    faults = []
    for at, line in enumerate(bins):
        power = uniform_filter1d(np.abs(before[:, at]) ** 2, 5) + FLOOR
        crossed = after[:, at] * np.conj(before[:, at])
        inside, across = (
            uniform_filter1d(part, 5) / power for part in (crossed.real, crossed.imag)
        )
        left = np.sqrt(uniform_filter1d(np.abs(after[:, at]) ** 2, 5) / power)
        gone = alive & (left < HUM_GONE)
        if gone.sum() * step < 1:
            continue
        level = decibels(power)
        even = alive & (np.abs(level - np.median(level[gone])) < HUM_EVEN)
        stays = even & (inside > HUM_LEFT) & (np.abs(across) < HUM_ACROSS * inside)
        for a, b in spans(stays, step, HUM_SECONDS):
            size = float(100 * np.median(inside[a:b]))
            loud = float((level[a:b] + decibels(left[a:b] ** 2)).max() - top)
            if loud > AUDIBLE:
                where = [int(hertz[line])]
                faults.append(
                    Fault(
                        "hum left beside a note", a * step, b * step, where, size, loud
                    )
                )
    return faults


def swelling(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> tuple[list[Fault], float, list[Fault]]:
    window, hop = (8192, 512)
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    before = spectrum(recording, window, hop)
    reach = 2 * (window // 2 // hop) + 1
    alive = sounding(recording, rate, hop, len(before)).astype(int)
    alive = minimum_filter1d(alive, reach, mode="constant") > 0
    voiced = sung(cleaned, rate, top, step, len(before))
    rest = alive & (maximum_filter1d(voiced, reach) < 0.05)
    known = float(rest.sum() * step)
    if known < SWELL_REST:
        return ([], known, [])
    usual = decibels(np.median(before[rest], axis=0))
    stands = usual - side_level(usual[None], 3, 8)[0]
    marked = (stands > SWELL_STANDS) & (usual >= maximum_filter1d(usual, 7))
    found = np.flatnonzero(marked & (hertz > HUM_FROM) & (hertz < LINE_TOP))
    if not len(found):
        return ([], known, [])

    def at_lines(power: np.ndarray) -> np.ndarray:
        return np.stack([power[:, line - 1 : line + 2].sum(1) for line in found])

    whole = at_lines(before)
    taken = at_lines(spectrum(recording - cleaned, window, hop))
    voice = at_lines(spectrum(cleaned, window, hop))
    span = max(1, round(SWELL_SMOOTH / step))
    stood, cut = (
        decibels(uniform_filter1d(power, span, axis=1)) - top
        for power in (whole, taken)
    )
    own = np.median(stood[:, rest], axis=1)
    wanders = own - np.percentile(stood[:, rest], 5, axis=1)
    covered = uniform_filter1d(voice, 5, axis=1) * 10 ** (SWELL_BARE / 10)
    bare = alive & (covered < uniform_filter1d(taken, 5, axis=1))
    seen = uniform_filter1d(bare.astype(float), span, axis=1)
    alone = decibels(
        uniform_filter1d(whole * bare, span, axis=1) / np.maximum(seen, 1e-09)
    )
    changed = np.where(bare & (seen > 0.5), alone - top - own[:, None], np.nan)
    around = 2 * round(SWELL_NEAR / step) + 1
    faults: list[Fault] = []
    unsure: list[Fault] = []
    for line in np.flatnonzero(wanders <= SWELL_WANDERS):
        share = uniform_filter1d(bare[line].astype(float), around)
        beside = uniform_filter1d(whole[line] * bare[line], around) / np.maximum(
            share, 1e-09
        )
        near = share * around * step > SWELL_ENOUGH
        level = np.where(near, np.maximum(own[line], decibels(beside) - top), own[line])
        kin = relatives(changed, line, step)
        told = near.copy()
        if len(kin):
            together = np.isfinite(changed[kin]).sum(0) >= SWELL_KIN
            shift = np.nanmedian(np.where(together, changed[kin], 0.0), axis=0)
            level = np.where(together, np.maximum(level, own[line] + shift), level)
            told |= together
        over = cut[line] - level
        up = alive & (voiced > 0.5) & (over > max(SWELL_OVER, wanders[line]))
        up &= (stood[line] - cut[line] > SWELL_HIDDEN) & (cut[line] > AUDIBLE)
        where = [int(hertz[found[line]])]
        for marked_here, named, kind in (
            (up & told, faults, "hum swells under the voice"),
            (up & ~told, unsure, SWELL_UNSURE),
        ):
            for a, b in spans(marked_here, step, SWELL_SECONDS):
                size, loud = (float(over[a:b].max()), float(cut[line, a:b].max()))
                named.append(Fault(kind, a * step, b * step, where, size, loud))
    return (faults, known, unsure)


def relatives(changed: np.ndarray, line: int, step: float) -> np.ndarray:
    apart = changed - changed[line]
    both = np.isfinite(apart)
    enough = both.sum(1) * step > SWELL_REST
    enough[line] = False
    square = np.where(both, apart, 0.0) ** 2
    spread = np.sqrt(square.sum(1) / np.maximum(both.sum(1), 1))
    return np.flatnonzero(enough & (spread < SWELL_ALIKE))


def low_spectrum(sound: np.ndarray, rate: int, window: int, hop: int) -> np.ndarray:
    shape = blackmanharris(window, sym=False)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(sound, window // 2), window
    )[::hop]
    kept = np.searchsorted(np.fft.rfftfreq(window, 1 / rate), 2100)
    parts = np.array_split(frames, max(1, len(frames) // 500))
    power = [np.abs(np.fft.rfft(part * shape, axis=1)[:, :kept]) ** 2 for part in parts]
    return np.concatenate(power) / (shape**2).sum()


def lowest_partial(power: np.ndarray, hertz: np.ndarray, top: float) -> np.ndarray:
    level = decibels(power)
    reach = 2 * round(40 / hertz[1]) + 1
    peak = level >= maximum_filter1d(level, reach, axis=1)
    peak &= level + maximum_filter1d(-level, reach, axis=1) > 18
    peak &= (hertz > 70) & (hertz < 2000) & (level > top - 50)
    strong = np.where(peak, level, -np.inf).max(1, keepdims=True)
    peak &= level > strong - 30
    found = np.full(len(level), np.nan)
    for frame in np.flatnonzero(peak.sum(1) >= 3):
        partials = hertz[peak[frame]]
        found[frame] = min(partials[0], np.median(np.diff(partials)))
    return found


def below_notes(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> tuple[list[Fault], float]:
    window, hop = (8192, 441)
    step = hop / rate
    before, after = (
        low_spectrum(sound, rate, window, hop) for sound in (recording, cleaned)
    )
    hertz = np.fft.rfftfreq(window, 1 / rate)[: before.shape[1]]
    alive = sounding(recording, rate, hop, len(before)).astype(float)
    alive = (
        uniform_filter1d(alive, 2 * (window // 2 // hop) + 1, mode="constant") > 0.99
    )
    lowest = lowest_partial(after, hertz, top)
    told = np.isfinite(lowest)
    share = uniform_filter1d((told & alive).astype(float), 21)
    rest = alive & (share < 0.05)
    if rest.sum() * step < 0.2:
        return ([], 0.0)
    edge = BELOW_SHARE * minimum_filter1d(np.where(told, lowest, np.inf), 21)
    edge = np.minimum(edge, BELOW_TOP)
    first = int(np.ceil(BELOW_FROM / hertz[1]))
    last = np.maximum((edge / hertz[1]).astype(int), first)
    room_power = np.median(before[rest], axis=0) / 0.693
    at = np.arange(len(before))

    def below(power: np.ndarray) -> np.ndarray:
        sums = np.cumsum(np.pad(power, ((0, 0), (1, 0))), axis=1)
        return decibels(sums[at, last + 1] - sums[at, first]) - top

    usual = below(np.broadcast_to(room_power, before.shape))
    between = told & alive & (share > 0.7) & (edge > BELOW_FROM + BELOW_WIDE)
    between &= below(before) < usual + BELOW_STROKE
    left = below(after)
    stays = between & (left > BELOW_LEVEL) & (usual - left < BELOW_ROOM)
    faults = []
    for a, b in spans(stays, step, BELOW_SECONDS):
        where = [int(BELOW_FROM), int(np.median(edge[a:b]))]
        size, level = (
            float(np.median((usual - left)[a:b])),
            float(np.median(left[a:b])),
        )
        name = "rumble left below the notes"
        faults.append(Fault(name, a * step, b * step, where, size, level))
    return (faults, float(between.sum() * step))


def lines(
    recording: np.ndarray,
    noise: np.ndarray,
    rate: int,
    window: int,
    top: float,
    standing: np.ndarray,
) -> list[tuple[float, float, int, float, float]]:
    hop = window // 8
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    span = max(1, round(0.14 / step))
    power = uniform_filter1d(spectrum(noise, window, hop), span, axis=0)
    alive = sounding(recording, rate, hop, len(power))
    if alive.sum() * step < 1:
        return []
    ratio = power / (np.median(power[alive], axis=0) + FLOOR)
    far = max(6, round(150 / hertz[1]))
    ratio = ratio[:, : np.searchsorted(hertz, LINE_TOP) + far + 1]
    pitch = hertz[: ratio.shape[1]]
    ring = np.pad(ratio, ((0, 0), (far, far)), mode="wrap")
    wide = np.lib.stride_tricks.sliding_window_view(ring, 2 * far + 1, axis=1)
    beside = (wide[..., : far - 2].sum(-1) + wide[..., far + 3 :].sum(-1)) / (
        2 * far - 4
    )
    stands = decibels(ratio) - decibels(beside)
    sure = stands * np.sqrt(1 + 0.14 * rate / window * 1.6) / 5.6
    hit = (stands >= maximum_filter1d(stands, 5, axis=1)) & (sure > LINE_SURE)
    hit &= (stands > LINE_STANDS) & (pitch > 90) & (pitch < LINE_TOP) & alive[:, None]
    hit &= ~standing[: ratio.shape[1]]
    found = []
    for track in tracks(hit, step, LINE_SECONDS):
        frames, bins = track.T
        size = float(sure[frames, bins].mean() * np.sqrt(len(track) * step / 0.14))
        level = float(decibels(power[frames, bins]).max() - top)
        if level < AUDIBLE:
            continue
        start, end = (frames[0] * step, (frames[-1] + 1) * step)
        found.append((start, end, int(pitch[int(np.median(bins))]), size, level))
    return found


def notes(
    recording: np.ndarray,
    noise: np.ndarray,
    rate: int,
    top: float,
    standing: dict[int, np.ndarray],
) -> list[Fault]:
    faults = []
    for window in WINDOWS:
        found = sorted(lines(recording, noise, rate, window, top, standing[window]))
        used: set[int] = set()
        for i, first in enumerate(found):
            if i in used:
                continue
            group = [
                j
                for j, other in enumerate(found)
                if j not in used and 0 <= other[0] - first[0] <= LINE_APART
            ]
            strongest = max(found[j][3] for j in group)
            if strongest < LINE_ALONE and len(group) < LINE_TOGETHER:
                continue
            used.update(group)
            some = [found[j] for j in group]
            pitches = sorted({s[2] for s in some})
            end, level = (max(s[1] for s in some), max(s[4] for s in some))
            faults.append(
                Fault(
                    "note in the noise", first[0], end, pitches, float(strongest), level
                )
            )
    return faults


def glides(
    recording: np.ndarray, noise: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (1024, 256)
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    power = spectrum(noise, window, hop)
    alive = sounding(recording, rate, hop, len(power))
    if alive.sum() * step < 1:
        return []
    ratio = (power / (np.median(power[alive], axis=0) / 0.693 + FLOOR)).astype(
        np.float32
    )
    half = round(0.07 / step)
    best = np.zeros_like(ratio)
    steepest = GLIDE_STEEP * step / hertz[1]
    reach = round(steepest * half)
    ring = np.pad(ratio, ((half, half), (reach, reach)), mode="wrap")
    for slope in np.linspace(-steepest, steepest, GLIDE_SLOPES):
        path = np.zeros_like(ratio)
        for shift in range(-half, half + 1):
            row, column = (half + shift, reach + round(slope * shift))
            path += ring[row : row + len(ratio), column : column + ratio.shape[1]]
        best = np.maximum(best, path / (2 * half + 1))
    level = decibels(best)
    stands = level - side_level(level, 5, 14)
    hit = (stands >= maximum_filter1d(stands, 7, axis=1)) & (stands > GLIDE_STANDS)
    hit &= (hertz > 1000) & (hertz < LINE_TOP) & alive[:, None]
    faults = []
    for track in tracks(hit, step, GLIDE_SECONDS):
        frames, bins = track.T
        size = float(stands[frames, bins].mean() * np.sqrt(len(track) * step / 0.14))
        loud = float(decibels(power[frames, bins]).max() - top)
        moved = np.ptp(hertz[bins])
        if size < GLIDE_SURE or moved < GLIDE_MOVES or loud < AUDIBLE:
            continue
        ends = [int(hertz[bins[0]]), int(hertz[bins[-1]])]
        start, end = (frames[0] * step, (frames[-1] + 1) * step)
        faults.append(Fault("gliding line in the noise", start, end, ends, size, loud))
    return faults


def strongest(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sums = np.cumsum(np.pad(power, ((0, 0), (1, 0))), axis=1)
    wide = sums[:, TONE_WIDE:] - sums[:, :-TONE_WIDE]
    return (wide.max(1) / (sums[:, -1] + FLOOR), wide.argmax(1) + TONE_WIDE // 2)


@cache
def by_chance(bins: int) -> float:
    draw = np.random.default_rng(1)
    waves = draw.normal(size=(8000, bins + 2)) + 1j * draw.normal(size=(8000, bins + 2))
    windowed = waves[:, 1:-1] - 0.5 * (waves[:, :-2] + waves[:, 2:])
    return float(np.quantile(strongest(np.abs(windowed) ** 2)[0], 0.998))


def tones(
    recording: np.ndarray, noise: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (2 * round(TONE_WINDOW * rate / 2), round(TONE_STEP * rate))
    step = hop / rate
    hertz = np.fft.rfftfreq(window, 1 / rate)
    power = spectrum(noise, window, hop)
    before = spectrum(recording, window, hop)
    reach = 2 * round(TONE_WINDOW / 2 / step) + 1
    alive = sounding(recording, rate, hop, len(power)).astype(float)
    alive = uniform_filter1d(alive, reach, mode="constant") > 0.99
    if alive.sum() * step < 1:
        return []
    hit = np.zeros(power.shape, bool)
    for low in TONE_FROM * 2 ** np.arange(0, np.log2(TONE_TOP / TONE_FROM) - 0.2, 0.1):
        first, last = np.searchsorted(hertz, [low, low * 2**0.2])
        share, line = strongest(power[:, first:last])
        chance = by_chance(min(last - first, 250))
        need = max(TONE_SHARE, min(TONE_TIMES * chance, (1 + chance) / 2))
        frames = np.flatnonzero((share > need) & alive)
        hit[frames, first + line[frames]] = True
    faults = []
    for track in tracks(hit, step, TONE_SECONDS):
        frames, bins = track.T
        line = int(np.median(bins))
        near = slice(max(0, line - 3), line + 4)
        if hit[:, near].any(1).sum() > TONE_USUAL * alive.sum():
            continue
        far = max(8, round(0.07 * line))
        beside = np.r_[max(1, line - far) : line - 4, line + 5 : line + far + 1]
        alone = decibels(power[:, near].sum(1))
        around = decibels(power[:, beside].mean(1))
        held = slice(frames[0], frames[-1] + 1)
        swing = float(
            np.median((alone - around)[held]) - np.median((alone - around)[alive])
        )
        hidden = float(np.median(decibels(before[held, near].sum(1)) - alone[held]))
        level = float(alone[held].max() - top)
        if swing < TONE_SWING or hidden < TONE_HIDDEN or level < AUDIBLE:
            continue
        start, end = (frames[0] * step, (frames[-1] + 1) * step)
        faults.append(
            Fault(
                "noise turns into a tone", start, end, [int(hertz[line])], swing, level
            )
        )
    return faults


def room(recording: np.ndarray, rate: int, hop: int, rest: np.ndarray) -> np.ndarray:
    levels = band_levels(recording, rate, RANGES, 2048, hop, 4)[:, : len(rest)]
    alive = sounding(recording, rate, hop, len(rest))
    usual = np.percentile(levels[:, alive], 20, axis=1)[:, None]
    fall = usual - levels
    gated = (fall.min(0) > GATE_DROP) & (np.ptp(fall, axis=0) < GATE_ALIKE)
    kept = alive & ~(maximum_filter1d(gated.astype(int), 21) > 0)
    least = levels[:, kept].min(1)
    quiet = kept & rest
    middle_level = np.median(levels[:, quiet], axis=1) if quiet.any() else least
    return levels - (least + 2 * np.clip(middle_level - least, 0, SURGE))[:, None]


def otherwise(
    recording: np.ndarray, older: np.ndarray, cleaned: np.ndarray, rate: int
) -> dict[str, list[Fault]]:
    count = min(map(len, (recording, older, cleaned)))
    recording, older, cleaned = (recording[:count], older[:count], cleaned[:count])
    hop = 441
    step = hop / rate
    top = loudest(recording)
    was, now = (
        band_levels(sound, rate, RANGES, 2048, hop, 4) for sound in (older, cleaned)
    )
    frames = was.shape[1]
    rest = np.maximum(
        sung(older, rate, top, step, frames), sung(cleaned, rate, top, step, frames)
    )
    above = room(recording, rate, hop, rest < 0.5)
    alive = sounding(recording, rate, hop, frames)
    told: dict[str, list[Fault]] = {name: [] for name in OTHERWISE}
    for back, gain, louder in ((True, now - was, now), (False, was - now, was)):
        for band, low in enumerate(RANGES[:-1]):
            marked = alive & (gain[band] > OTHER) & (louder[band] - top > OTHER_LEVEL)
            for a, b in spans(marked, step, OTHER_SECONDS):
                over = above[band + 1 : band + 1 + COVER_RANGES, a:b]
                if np.median(above[band, a:b]) > 0:
                    name = "a sound is back" if back else "a sound is gone"
                elif not back and over.size and (np.median(over, axis=1).max() > COVER):
                    name = "taken beside a sound"
                else:
                    name = "room noise is back" if back else "room noise is gone"
                size, level = (
                    float(gain[band, a:b].max()),
                    float(louder[band, a:b].max() - top),
                )
                where = [low, RANGES[band + 1]]
                told[name].append(Fault(name, a * step, b * step, where, size, level))
    return told


def under_singing(
    recording: np.ndarray, cleaned: np.ndarray, noise: np.ndarray, rate: int
) -> dict[str, list[float | None]]:
    window, hop = (2048, 512)
    step = hop / rate
    taken, left = (spectrum(sound, window, hop) for sound in (noise, cleaned))
    hertz = np.fft.rfftfreq(window, 1 / rate)
    alive = sounding(recording, rate, hop, len(taken))
    told: dict[str, list[float | None]] = {"likeness": [], "louder": [], "holes": []}
    for low, high in itertools.pairwise(BANDS):
        inside = (hertz >= low) & (hertz < high)
        cut = decibels(uniform_filter1d(taken[:, inside].mean(1), 6))[alive]
        voice = decibels(uniform_filter1d(left[:, inside].mean(1), 6))[alive]
        if len(cut) * step < 1:
            for name in told:  # noqa: PLC0206
                told[name].append(None)
            continue
        own = float(np.median(cut))
        loud, soft = (voice > own + 12, voice < own - 3)
        enough = min(loud.sum(), soft.sum()) * step > 0.17
        heard = np.maximum(voice, own - 20)
        moving = min(cut.std(), heard.std()) > 1e-06
        told["likeness"].append(float(np.corrcoef(cut, heard)[0, 1]) if moving else 0.0)
        gap = float(np.median(cut[loud]) - np.median(cut[soft])) if enough else None
        told["louder"].append(gap)
        cells = taken[alive][:, inside]
        rest = cells[soft] if soft.sum() * step > 0.3 else cells
        even = np.median(rest, 0) / 0.693 + FLOOR
        covered = left[alive][:, inside] / even > 30
        holes = (
            float(((cells / even)[covered] < 0.1).mean())
            if covered.sum() > 200
            else None
        )
        told["holes"].append(holes)
    return told


def follows(told: dict[str, list[float | None]]) -> bool:
    pairs = zip(told["likeness"], told["louder"], strict=True)
    bands = [
        1
        for like, gap in pairs
        if like and gap and (like > FOLLOW_LIKENESS) and (gap > FOLLOW_LOUDER)
    ]
    return len(bands) >= FOLLOW_BANDS


def under_told(
    recording: np.ndarray, cleaned: np.ndarray, noise: np.ndarray, rate: int
) -> tuple[list[Fault], dict]:
    told = under_singing(recording, cleaned, noise, rate)
    if not follows(told):
        return ([], told)
    size = float(np.median([gap for gap in told["louder"] if gap is not None]))
    length = len(noise) / rate
    where = list(BANDS[:-1])
    return ([Fault("noise follows the voice", 0.0, length, where, size, 0.0)], told)


def middle(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return float(np.median(known)) if known else None


def amounts(
    faults: list[Fault],
    under: list[dict],
    above: list[np.ndarray],
    below: float,
    rests: float,
) -> dict:

    def seconds(kind: str) -> float:
        return float(sum(f.end - f.start for f in faults if f.kind == kind))

    louder = [gap for piece in under for gap in piece["louder"]]
    holes = [share for piece in under for share in piece["holes"][:3]]
    share, gap = (middle(holes), middle(louder))
    return {
        "ringing": seconds("ringing"),
        "standing line that moves": seconds("standing line that moves"),
        "hum left beside a note": seconds("hum left beside a note"),
        "rumble left below the notes": (
            seconds("rumble left below the notes") if below >= BELOW_KNOWN else None
        ),
        "rise in a rest": seconds("rise in a rest"),
        "over the floor": float(np.median(above)) if above else None,
        "note in the noise": seconds("note in the noise"),
        "gliding line in the noise": seconds("gliding line in the noise"),
        "noise turns into a tone": seconds("noise turns into a tone"),
        "hum swells under the voice": (
            seconds("hum swells under the voice") if rests >= SWELL_REST else None
        ),
        "noise follows the voice": None if gap is None else max(gap, 0.0),
        "noise left under the singing": None if gap is None else max(-gap, 0.0),
        "holes": None if share is None else 100 * share,
    }


def judge(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float | None = None
) -> dict:
    count = min(len(recording), len(cleaned))
    recording, cleaned = (recording[:count], cleaned[:count])
    noise = recording - cleaned
    top = loudest(recording) if top is None else top
    floor = quietest(recording, rate)
    standing = {window: standing_lines(recording, rate, window) for window in WINDOWS}
    pieces = max(1, round(count / rate / PIECE_SECONDS))
    edges = np.linspace(0, count, pieces + 1).astype(int)
    faults = moving_lines(recording, cleaned, rate, top)
    faults += left_beside(recording, cleaned, rate, top)
    rumble, below = below_notes(recording, cleaned, rate, top)
    faults += rumble
    swells, rests, unsure = swelling(recording, cleaned, rate, top)
    faults += swells
    under, heights = ([], [])
    for a, b in itertools.pairwise(edges):
        before, after, cut = (recording[a:b], cleaned[a:b], noise[a:b])
        found = ringing(before, after, rate, top)
        found += rises(before, after, cut, rate, top)
        high, above = over_floor(before, after, cut, rate, top, floor)
        found += high
        found += notes(before, cut, rate, top, standing)
        found += glides(before, cut, rate, top)
        found += tones(before, cut, rate, top)
        same, told = under_told(before, after, cut, rate)
        found += same
        if above is not None:
            heights.append(above)
        for fault in found:
            fault.start += a / rate
            fault.end += a / rate
        faults += found
        under.append({"from": round(a / rate, 2), "to": round(b / rate, 2), **told})
    return {
        "amounts": amounts(faults, under, heights, below, rests),
        "worst": {kind: [asdict(f) for f in worst(faults, kind)] for kind in KINDS},
        "faults": [asdict(fault) for fault in sorted(faults, key=lambda f: f.start)],
        "under the singing": under,
        SWELL_UNSURE: [asdict(fault) for fault in unsure],
    }


def together(faults: list[Fault]) -> list[Fault]:
    places: list[Fault] = []
    for fault in sorted(faults, key=lambda f: f.start):
        if places and fault.start <= places[-1].end + LINE_APART:
            last = places[-1]
            hertz = sorted({*last.hertz, *fault.hertz})
            end = max(last.end, fault.end)
            size, level = (max(last.size, fault.size), max(last.level, fault.level))
            places[-1] = Fault(last.kind, last.start, end, hertz, size, level)
        else:
            places.append(fault)
    return places


def worst(faults: list[Fault], kind: str) -> list[Fault]:
    places = together([fault for fault in faults if fault.kind == kind])
    by_level = kind in ("ringing", "rumble left below the notes")
    places.sort(key=lambda f: f.level if by_level else f.size, reverse=True)
    return places[:WORST]


def compare(old: dict, new: dict) -> dict[str, str]:
    told = {}
    for kind, margin in ALIKE.items():
        before, after = (old["amounts"][kind], new["amounts"][kind])
        if before is None or after is None:
            told[kind] = "not known"
        elif abs(before - after) <= margin:
            told[kind] = "alike"
        else:
            told[kind] = "new" if after < before else "old"
    return told


def passes(told: dict) -> bool:
    kept = all(
        (not found for name, found in told["otherwise"].items() if not OTHERWISE[name])
    )
    worse = any(told["better"][kind] == "old" for kind in NO_WORSE)
    return (
        kept
        and (not worse)
        and (not told["cleaned"]["amounts"]["noise turns into a tone"])
    )


def read(path: Path) -> tuple[np.ndarray, int]:
    sound, rate = sf.read(path, always_2d=True)
    return (sound.mean(1), rate)


def show(told: dict) -> None:
    for kind, unit in KINDS.items():
        amount = told["amounts"][kind]
        emit(f"{kind}: {('not known' if amount is None else f'{amount:.1f} {unit}')}")
        for fault in told["worst"][kind]:
            pitches = fault["hertz"]
            where = ", ".join(str(h) for h in pitches[:8]) + (
                " ..." if len(pitches) > 8 else ""
            )
            emit(
                f"{fault['start']:9.2f} - {fault['end']:.2f} s, {where} Hz, size {fault['size']:.1f}, {fault['level']:.0f} dB from the loudest"  # noqa: E501
            )


def show_otherwise(told: dict) -> None:
    emit("== where the new cut does otherwise than the older one, by 10 dB or more")
    for name, found in told["otherwise"].items():
        emit(
            f"{name}: {sum(f['end'] - f['start'] for f in found):.2f} s, all ranges added"  # noqa: E501
        )
        for band in sorted({tuple(f["hertz"]) for f in found}):
            inside = [f for f in found if tuple(f["hertz"]) == band]
            longest = sorted(inside, key=lambda f: f["start"] - f["end"])[:4]
            where = ", ".join(
                f"{f['start']:.2f} - {f['end']:.2f} s at {f['level']:.0f} dB"
                for f in longest
            )
            emit(f"    {band[0]} to {band[1]} Hz, {len(inside)} places: {where}")
    emit(
        "== may stand for a piece called good:",
        "yes" if passes(told) else "no, hear it again",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Judge a cut of noise without knowing how it was made. "
            "It takes the recording and the cleaned sound, makes "
            "the noise as their difference, so that no gain of a "
            "file can deceive it, and names the three worst places "
            "of each kind: a lone line in the cleaned sound that "
            "the recording does not have, a line that stands still "
            "in the recording and moves in the cleaned sound, a hum "
            "that is gone from the rests and stays beside a note, a "
            "rumble that stays below the notes while they sound, a "
            "rise of the noise in a rest, a noise in the rests that "
            "lies over the quietest 40 ms of the recording, so that "
            "breath went with it, a note or a gliding line in the "
            "noise apart from the standing lines of the recording, "
            "a noise that turns into a tone under a louder sound, a "
            "hum that stands higher under the voice than in the "
            "rests and in the bare moments beside, a noise that "
            "grows or falls with the voice, and holes in it under "
            "the singing. With an older cut of the same recording "
            "it says for each kind which cut is better, and where "
            "the new one leaves or takes 10 dB more, and whether "
            "that was a sound or the room. It is no yes or no: "
            "pieces the listener calls good have such places too. "
            "It says where to look."
        )
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("cleaned", type=Path)
    parser.add_argument("--older", type=Path, help="an older cut of the same recording")
    parser.add_argument(
        "--out", type=Path, help="write everything as JSON to this file"
    )
    args = parser.parse_args()
    recording, rate = read(args.recording)
    told = {}
    for name, path in (("older", args.older), ("cleaned", args.cleaned)):
        if path is None:
            continue
        cleaned, cleaned_rate = read(path)
        if rate != cleaned_rate:
            parser.error(f"{path} has another rate than the recording")
        told[name] = judge(recording, cleaned, rate)
        emit(f"== {path}")
        show(told[name])
    if args.older:
        told["better"] = compare(told["older"], told["cleaned"])
        other = otherwise(recording, read(args.older)[0], read(args.cleaned)[0], rate)
        told["otherwise"] = {
            name: [asdict(f) for f in found] for name, found in other.items()
        }
        emit("== better cut")
        for kind, name in told["better"].items():
            emit(f"{kind}: {name}")
        show_otherwise(told)
    if args.out:
        args.out.write_text(json.dumps(told, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
