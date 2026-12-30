# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, percentile_filter, uniform_filter1d

from musetric_toolkit.stem_sources.clean.judge_cut import (
    AUDIBLE,
    KINDS,
    RANGES,
    SWELL_UNSURE,
    Fault,
    band_levels,
    decibels,
    judge,
    loudest,
    sounding,
    spans,
    spectrum,
    sung,
    together,
)
from musetric_toolkit.stem_sources.output import emit

if TYPE_CHECKING:
    from collections.abc import Iterator

PASSAGE = 24.0
BESIDE = 4.0
PIECE = 12.0
LOUD = 12.0
HOP = 441
LEAST = 1.0
LEFT_STEADY = 4.0
LEFT_NEAR = 5.0
LEFT_KEPT = 10.0
LEFT_LEVEL = -85.0
LEFT_BANDS = 2
LEFT_SECONDS = 0.25
JUMP_AFTER = 1.5
JUMP_GAP = 0.1
JUMP_ENOUGH = 0.7
JUMP_TOGETHER = 5.0
JUMP_BANDS = 3
JUMP_ALONE = 9.0
JUMP_TRUE = 3.0
JUMP_ALL = 2.5
JUMP_BARE = 6.0
JUMP_HEARD = 4
JUMP_LEAST = -100.0
DEPTH_REST = 0.4
DEPTH_LOW = 10
DEPTH_LESS = 5.0
DEPTH_HEARD = -25.0
DEPTH_SECONDS = 0.2
UNDER_SMOOTH = 0.5
UNDER_REACH = 8.0
UNDER_LOUDER = 5.0
UNDER_LOWER = 8.0
UNDER_BANDS = 3
UNDER_SECONDS = 0.4
CLICK_SECONDS = 0.001
CLICK_AROUND = 0.05
CLICK_STANDS = 12.0
CLICK_AGAINST = 0.5
CLICK_OWN = 6.0
CLICK_LEVEL = -85.0
GAP_WINDOW = 0.002
GAP_SMOOTH = 3
GAP_AROUND = 0.5
GAP_DEEP = 15.0
GAP_SECONDS = 0.01
GAP_LEVEL = -115.0
MUTED_LEVEL = -90.0
MUTED_SECONDS = 0.01
HOLE_BANDS = (200, 1600)
HOLE_SECONDS = 1.0
HOLE_CLEAR = 30.0
HOLE_DEEP = 0.1
HOLE_CELLS = 150
HOLE_SHARE = 30.0
SIDES_LEVEL = -70.0
ENDS = 1.0
WORST = 3
WHOLE = {
    "noise left in a rest": "seconds",
    "cut less deep than elsewhere": "seconds",
    "sound in a muted place": "seconds",
    "noise jumps": "places",
    "click in the noise": "places",
    "gap in the noise": "seconds",
    "noise louder under the voice": "seconds",
    "noise missing under the voice": "seconds",
    "holes at a place": "seconds",
}
SKIPPED = ("noise follows the voice",)


def cuts(count: int, rate: int) -> Iterator[tuple[int, int, int, int]]:
    number = max(1, round(count / rate / PASSAGE))
    edges = np.linspace(0, count, number + 1).astype(int)
    beside = round(BESIDE * rate / HOP) * HOP
    edges[1:-1] = edges[1:-1] // HOP * HOP
    for first, last in itertools.pairwise(edges):
        yield (
            int(first),
            int(last),
            max(0, int(first) - beside),
            min(count, int(last) + beside),
        )


def loud_singing(recording: np.ndarray, rate: int) -> float:
    parts = np.array_split(recording, max(1, round(len(recording) / rate / PIECE)))
    levels = np.array([loudest(part) for part in parts])
    return float(np.median(levels[levels > levels.max() - LOUD]))


def along(
    sound: np.ndarray, rate: int, window: int = 2048, smooth: int = 4
) -> np.ndarray:
    count = len(sound) // HOP + 1
    levels = np.zeros((len(RANGES) - 1, count), np.float32)
    for first, last, start, end in cuts(len(sound), rate):
        part = band_levels(sound[start:end], rate, RANGES, window, HOP, smooth)
        kept = slice(first // HOP, count if last == len(sound) else last // HOP)
        levels[:, kept] = part[:, kept.start - start // HOP : kept.stop - start // HOP]
    return levels


def sung_along(cleaned: np.ndarray, rate: int, top: float) -> np.ndarray:
    count = len(cleaned) // HOP + 1
    share = np.zeros(count)
    for first, last, start, end in cuts(len(cleaned), rate):
        part = sung(cleaned[start:end], rate, top, HOP / rate, (end - start) // HOP + 1)
        kept = slice(first // HOP, count if last == len(cleaned) else last // HOP)
        share[kept] = part[kept.start - start // HOP : kept.stop - start // HOP]
    return share


def average(
    level: np.ndarray, counted: np.ndarray, reach: int
) -> tuple[np.ndarray, np.ndarray]:
    share = uniform_filter1d(counted.astype(float), reach, axis=-1, mode="constant")
    power = uniform_filter1d(
        10 ** (level / 10) * counted, reach, axis=1, mode="constant"
    )
    return (decibels(power / np.maximum(share, 1e-09)), share * reach)


def lasting(
    level: np.ndarray, counted: np.ndarray, reach: int, least: float
) -> tuple[np.ndarray, np.ndarray]:
    share = uniform_filter1d(counted.astype(float), reach, axis=-1, mode="constant")
    heard = np.maximum(level, least) * counted
    whole = uniform_filter1d(heard, reach, axis=1, mode="constant")
    return (whole / np.maximum(share, 1e-09), share * reach)


def usual_room(recorded: np.ndarray, rest: np.ndarray, step: float) -> np.ndarray:
    reach = 2 * round(LEFT_NEAR / step) + 1
    room = np.full(recorded.shape, np.nan)
    at = np.flatnonzero(rest)
    if len(at) * step < LEAST:
        return room
    for band, row in enumerate(recorded):
        near = percentile_filter(row[at], 25, size=min(reach, len(at)), mode="nearest")
        room[band] = np.interp(np.arange(len(row)), at, near)
    return room


def left_in_rests(
    recorded: np.ndarray,
    kept: np.ndarray,
    room: np.ndarray,
    rest: np.ndarray,
    top: float,
    rate: int,
) -> list[Fault]:
    step = HOP / rate
    steady = recorded < room + LEFT_STEADY
    stays = steady & (kept > recorded - LEFT_KEPT) & (kept > top + LEFT_LEVEL) & rest
    faults = []
    for a, b in spans(stays.sum(0) >= LEFT_BANDS, step, LEFT_SECONDS):
        bands = np.flatnonzero(stays[:, a:b].mean(1) > 0.5)
        if len(bands):
            gone = np.median((recorded - kept)[bands, a:b])
            level = float(np.median(kept[bands, a:b], axis=1).max() - top)
            where = [RANGES[band] for band in bands]
            size = float(LEFT_KEPT - gone)
            faults.append(
                Fault("noise left in a rest", a * step, b * step, where, size, level)
            )
    return faults


def uneven(
    recorded: np.ndarray,
    kept: np.ndarray,
    room: np.ndarray,
    rest: np.ndarray,
    top: float,
    rate: int,
) -> tuple[list[Fault], np.ndarray]:
    step = HOP / rate
    unread = np.zeros(recorded.shape[1], bool)
    if np.isnan(room).any():
        return ([], unread)
    deep = np.full(recorded.shape, -np.inf)
    usual = np.zeros(len(recorded))
    counted = room.max(1) > top + LEFT_LEVEL
    size, least = (round(DEPTH_REST / step), round(DEPTH_SECONDS / step))
    runs = spans(rest, step, DEPTH_SECONDS)
    for band in np.flatnonzero(counted):
        steady = recorded[band] < room[band] + LEFT_STEADY
        for a, b in runs:
            at = a + np.flatnonzero(steady[a:b])
            if len(at) < least:
                continue
            depth = (kept - recorded)[band, at]
            near = percentile_filter(
                depth, DEPTH_LOW, size=min(size, len(at)), mode="nearest"
            )
            deep[band, a:b] = np.interp(np.arange(a, b), at, near)
        told = np.isfinite(deep[band])
        if told.sum() * step < DEPTH_REST:
            counted[band] = False
        else:
            usual[band] = np.median(deep[band, told])
    if counted.sum() < JUMP_BANDS:
        return ([], unread)
    less = (
        (deep > usual[:, None] + DEPTH_LESS) & (deep > DEPTH_HEARD) & counted[:, None]
    )
    less &= room + deep > top + LEFT_LEVEL
    enough = max(JUMP_BANDS, int(counted.sum()) - 2)
    faults = []
    for a, b in spans((less.sum(0) >= enough) & rest, step, DEPTH_SECONDS):
        bands = np.flatnonzero(less[:, a:b].mean(1) > 0.5)
        if len(bands):
            by = float(np.median((deep - usual[:, None])[bands, a:b]))
            loud = float(np.median(kept[bands, a:b], axis=1).max() - top)
            where = [RANGES[band] for band in bands]
            faults.append(
                Fault(
                    "cut less deep than elsewhere", a * step, b * step, where, by, loud
                )
            )
    return (faults, np.isfinite(deep[counted]).sum(0) >= enough)


def in_muted(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window = round(MUTED_SECONDS * rate)
    count = len(recording) // window
    parts = recording[: count * window].reshape(count, window)
    still = np.ptp(parts, axis=1) == 0
    level = (
        decibels((cleaned[: count * window].reshape(count, window) ** 2).sum(1)) - top
    )
    faults = []
    for a, b in spans(still & (level > MUTED_LEVEL), MUTED_SECONDS, MUTED_SECONDS):
        loud = float(level[a:b].max())
        place = (a * MUTED_SECONDS, b * MUTED_SECONDS)
        faults.append(
            Fault("sound in a muted place", *place, [], loud - MUTED_LEVEL, loud)
        )
    return faults


def jumps(
    recorded: np.ndarray,
    kept: np.ndarray,
    taken: np.ndarray,
    alive: np.ndarray,
    rest: np.ndarray,
    top: float,
    rate: int,
) -> list[Fault]:
    step = HOP / rate
    reach = round((JUMP_AFTER - JUMP_GAP) / step)
    away = round((JUMP_GAP + JUMP_AFTER) / 2 / step)
    count = len(alive)
    at = np.arange(count)
    before, after = (np.clip(at - away, 0, count - 1), np.clip(at + away, 0, count - 1))
    least = top + JUMP_LEAST
    level, seconds = lasting(taken, alive, reach, least)
    bare = alive & (rest | (kept < taken - JUMP_BARE))
    own, quiet = lasting(recorded, bare, reach, least)
    known = np.minimum(seconds[before], seconds[after]) * step > JUMP_ENOUGH
    known &= (at > away) & (at < count - away)
    step_up = level[:, after] - level[:, before]
    heard = np.maximum(level[:, after], level[:, before]) > top + AUDIBLE
    true = np.minimum(quiet[:, before], quiet[:, after]) * step > JUMP_ENOUGH / 2
    same = true & (np.abs(own[:, after] - own[:, before] - step_up) < JUMP_TRUE)
    counted = np.where(heard & known & ~same, step_up, 0.0)
    rise, fall = ((sign * counted > JUMP_TOGETHER).sum(0) for sign in (1, -1))
    most = np.abs(counted).max(0)
    marked = (np.maximum(rise, fall) >= JUMP_BANDS) | (most > JUMP_ALONE)
    own_step = np.where(true, own[:, after] - own[:, before], 0.0)
    all_heard = known & (heard.sum(0) >= JUMP_HEARD)
    change = np.full(count, 0.0)
    beyond = np.sign(step_up) * np.clip(
        np.sign(step_up) * (step_up - own_step), 0, np.abs(step_up)
    )
    apart = np.where(heard, beyond, np.nan)[:, all_heard]
    change[all_heard] = np.abs(np.nanmedian(apart, axis=0))
    marked |= change > JUMP_ALL
    counted = np.where(change > JUMP_ALL, np.where(heard & known, beyond, 0.0), counted)
    strength = np.abs(counted).sum(0)
    peak = strength >= maximum_filter1d(strength, 2 * round(JUMP_AFTER / step) + 1)
    faults = []
    for frame in np.flatnonzero(marked & peak & (strength > 0)):
        bands = np.flatnonzero(np.abs(counted[:, frame]) > min(JUMP_TOGETHER, JUMP_ALL))
        loud = float(
            np.maximum(level[:, after], level[:, before])[bands, frame].max() - top
        )
        place = (frame * step, (frame + 1) * step)
        where = [RANGES[band] for band in bands]
        size = float(np.abs(counted[:, frame]).max())
        faults.append(Fault("noise jumps", *place, where, size, loud))
    return faults


def turns(sound: np.ndarray, rate: int, window: int = 0) -> np.ndarray:
    window = window or round(CLICK_SECONDS * rate)
    turned = np.diff(sound, 2, prepend=0.0, append=0.0)
    count = len(turned) // window
    return turned[: count * window].reshape(count, window)


def clicks(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    around = 2 * round(CLICK_AROUND / CLICK_SECONDS) + 1
    step = round(CLICK_SECONDS * rate) / rate
    cut, kept = (turns(recording - cleaned, rate), turns(cleaned, rate))

    def stands(part: np.ndarray) -> np.ndarray:
        power = (part**2).mean(1)
        usual = percentile_filter(power, 75, size=around, mode="nearest")
        return decibels(power) - decibels(usual)

    alone = stands(cut)
    level = decibels((cut**2).sum(1)) - top
    against = -(cut * kept).sum(1) / np.maximum((cut**2).sum(1), 1e-20)
    marked = (
        (alone > CLICK_STANDS)
        & (level > CLICK_LEVEL)
        & (stands(cut + kept) < CLICK_OWN)
    )
    marked &= (against > CLICK_AGAINST) & (against < 2 - CLICK_AGAINST)
    faults = []
    for a, b in spans(maximum_filter1d(marked.astype(int), 9) > 0, step, step):
        size, loud = (float(alone[a:b].max()), float(level[a:b].max()))
        faults.append(Fault("click in the noise", a * step, b * step, [], size, loud))
    return faults


def gaps(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window = round(GAP_WINDOW * rate)
    step = window / rate
    around = 2 * round(GAP_AROUND / step) + 1
    level, stood = (
        decibels(uniform_filter1d((turns(sound, rate, window) ** 2).sum(1), GAP_SMOOTH))
        for sound in (recording - cleaned, recording)
    )
    usual = percentile_filter(level, 50, size=around, mode="nearest")
    lost = (
        (level < usual - GAP_DEEP)
        & (stood > usual - GAP_DEEP / 2)
        & (usual > top + GAP_LEVEL)
    )
    faults = []
    for a, b in spans(lost, step, GAP_SECONDS):
        size, loud = (float((usual - level)[a:b].max()), float(usual[a:b].max() - top))
        faults.append(Fault("gap in the noise", a * step, b * step, [], size, loud))
    return faults


def under_the_voice(
    taken: np.ndarray,
    room: np.ndarray,
    alive: np.ndarray,
    voiced: np.ndarray,
    top: float,
    rate: int,
) -> list[Fault]:
    step = HOP / rate
    if np.isnan(room).any():
        return []
    reach = 2 * round(UNDER_SMOOTH / 2 / step) + 1
    level, _ = average(taken, alive, reach)
    nearest = maximum_filter1d(
        (alive & ~voiced).astype(int), 2 * round(UNDER_REACH / step) + 1
    )
    here = alive & voiced & (nearest > 0)
    usual = room + decibels(np.array(1 / 0.85))
    over = level - usual
    faults = []
    for name, off in (
        (
            "noise louder under the voice",
            (over > UNDER_LOUDER) & (level > top + AUDIBLE),
        ),
        (
            "noise missing under the voice",
            (over < -UNDER_LOWER) & (usual > top + AUDIBLE),
        ),
    ):
        marked = (off.sum(0) >= UNDER_BANDS) & here
        for a, b in spans(marked, step, UNDER_SECONDS):
            bands = np.flatnonzero(off[:, a:b].mean(1) > 0.5)
            size = float(np.abs(np.median(over[:, a:b], axis=1)).max())
            loud = float(
                np.median(np.maximum(level, usual)[:, a:b], axis=1).max() - top
            )
            where = [RANGES[band] for band in bands]
            faults.append(Fault(name, a * step, b * step, where, size, loud))
    return faults


def holes(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> list[Fault]:
    window, hop = (2048, 512)
    step = hop / rate
    low, high = np.searchsorted(np.fft.rfftfreq(window, 1 / rate), HOLE_BANDS)
    taken, kept = (
        spectrum(sound, window, hop)[:, low:high]
        for sound in (recording - cleaned, cleaned)
    )
    alive = sounding(recording, rate, hop, len(taken))
    voiced = sung(cleaned, rate, top, step, len(taken)) > 0.5
    rest = alive & ~voiced
    if rest.sum() * step < LEAST:
        return []
    even = np.median(taken[rest], axis=0) / 0.693 + 1e-20
    covered = (kept / even > HOLE_CLEAR) & (alive & voiced)[:, None]
    empty = covered & (taken / even < HOLE_DEEP)
    reach = round(HOLE_SECONDS / step)
    cells = uniform_filter1d(covered.sum(1).astype(float), reach) * reach
    share = uniform_filter1d(empty.sum(1).astype(float), reach) * reach
    share = 100 * share / np.maximum(cells, 1)
    faults = []
    for a, b in spans((cells > HOLE_CELLS) & (share > HOLE_SHARE), step, step):
        size = float(share[a:b].max())
        faults.append(
            Fault("holes at a place", a * step, b * step, list(HOLE_BANDS), size, 0.0)
        )
    return faults


def moved(faults: list[Fault], by: float, first: float, last: float) -> list[Fault]:
    for fault in faults:
        fault.start += by
        fault.end += by
    return [fault for fault in faults if first <= (fault.start + fault.end) / 2 < last]


def by_passages(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> tuple[list[Fault], list[Fault], list[dict]]:
    faults, unsure, passages = ([], [], [])
    for first, last, start, end in cuts(len(recording), rate):
        before, after = (recording[start:end], cleaned[start:end])
        place = {"from": round(first / rate, 2), "to": round(last / rate, 2)}
        alive = sounding(before, rate, HOP, len(before) // HOP + 1).sum() * HOP / rate
        if alive < LEAST:
            passages.append({**place, "not known": ["muted"]})
            continue
        answer = judge(before, after, rate, top)
        inside = (first / rate, last / rate + (last == len(recording)))
        found = [
            Fault(**fault) for fault in answer["faults"] if fault["kind"] not in SKIPPED
        ]
        faults += moved(found, start / rate, *inside)
        open_hum = [Fault(**fault) for fault in answer[SWELL_UNSURE]]
        unsure += moved(open_hum, start / rate, *inside)
        faults += moved(holes(before, after, rate, top), start / rate, *inside)
        unknown = [kind for kind, amount in answer["amounts"].items() if amount is None]
        passages.append({**place, "not known": unknown})
    return (faults, unsure, passages)


def along_the_song(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float
) -> tuple[list[Fault], dict[str, np.ndarray]]:
    step = HOP / rate
    recorded, kept, taken = (
        along(sound, rate) for sound in (recording, cleaned, recording - cleaned)
    )
    alive = sounding(recording, rate, HOP, recorded.shape[1])
    voiced = sung_along(cleaned, rate, top)
    rest = alive & (maximum_filter1d(voiced, 2 * round(0.05 / step) + 1) < 0.5)
    room = usual_room(recorded, rest, step)
    faults = left_in_rests(recorded, kept, room, rest, top, rate)
    less_deep, read = uneven(recorded, kept, room, rest, top, rate)
    faults += less_deep
    faults += in_muted(recording, cleaned, rate, top)
    faults += jumps(recorded, kept, taken, alive, rest, top, rate)
    faults += clicks(recording, cleaned, rate, top)
    faults += gaps(recording, cleaned, rate, top)
    faults += under_the_voice(taken, room, alive, voiced > 0.5, top, rate)
    return (faults, {"rest": rest, "muted": ~alive, "read": read})


def judge_song(
    recording: np.ndarray, cleaned: np.ndarray, rate: int, top: float | None = None
) -> dict:
    lengths = [len(recording), len(cleaned)]
    count = min(lengths)
    recording, cleaned = (recording[:count], cleaned[:count])
    top = loud_singing(recording, rate) if top is None else top
    faults, moments = along_the_song(recording, cleaned, rate, top)
    inside, unsure, passages = by_passages(recording, cleaned, rate, top)
    faults = sorted(faults + inside, key=lambda fault: fault.start)
    step = HOP / rate
    for passage in passages:
        here = moments["read"][
            round(passage["from"] / step) : round(passage["to"] / step)
        ]
        if passage["not known"] != ["muted"] and (not here.any()):
            passage["not known"].append("cut less deep than elsewhere")
    seconds = count / rate
    ends = [f for f in faults if f.start < ENDS or f.end > seconds - ENDS]
    return {
        "lengths": lengths,
        "seconds": seconds,
        "loudest": top,
        "rests": float(moments["rest"].sum() * step),
        "muted": float(moments["muted"].sum() * step),
        "amounts": {
            kind: amount(faults, kind)
            for kind in (*KINDS, *WHOLE)
            if kind not in SKIPPED
        },
        "ends": [asdict(fault) for fault in ends],
        "passages": passages,
        SWELL_UNSURE: [asdict(fault) for fault in together(unsure)],
        "faults": [asdict(fault) for fault in faults],
    }


def middle_and_sides(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    sound, rate = sf.read(path, always_2d=True)
    sides = sound[:, 0] - sound[:, -1]
    return (sound.mean(1), sides / 2, rate)


def judge_stem(recording: Path, cleaned: Path) -> dict[str, dict]:
    middle, sides, rate = middle_and_sides(recording)
    middle_after, sides_after, rate_after = middle_and_sides(cleaned)
    if rate != rate_after:
        raise ValueError(f"{cleaned} has another rate than the recording")
    top = loud_singing(middle, rate)
    told = {"middle": judge_song(middle, middle_after, rate, top)}
    if max(loudest(sides), loudest(sides_after)) > top + SIDES_LEVEL:
        told["sides"] = judge_song(sides, sides_after, rate, top)
    return told


def amount(faults: list[Fault], kind: str) -> dict:
    places = together([fault for fault in faults if fault.kind == kind])
    return {
        "places": len(places),
        "seconds": float(sum(f.end - f.start for f in places)),
    }


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def show(answer: dict) -> None:
    emit(
        f"{answer['seconds']:.1f} s, rests {answer['rests']:.1f} s, muted {answer['muted']:.1f} s, lengths {answer['lengths']}"  # noqa: E501
    )
    faults = [Fault(**fault) for fault in answer["faults"]]
    for kind, told_amount in answer["amounts"].items():
        emit(f"{kind}: {told_amount['places']} places, {told_amount['seconds']:.1f} s")
        places = together([fault for fault in faults if fault.kind == kind])
        for fault in sorted(places, key=lambda f: -f.size)[:WORST]:
            where = ", ".join(str(hertz) for hertz in fault.hertz[:8])
            emit(
                f"    {clock(fault.start)} to {clock(fault.end)}, {where} Hz, size {fault.size:.1f}, {fault.level:.0f} dB from the loudest"  # noqa: E501
            )
    emit(f"{SWELL_UNSURE}: {len(answer[SWELL_UNSURE])} places")
    for fault in sorted(answer[SWELL_UNSURE], key=lambda f: -f["size"])[:WORST]:
        where = ", ".join(str(hertz) for hertz in fault["hertz"][:8])
        place = f"{clock(fault['start'])} to {clock(fault['end'])}"
        emit(f"    {place}, {where} Hz, size {fault['size']:.1f}")
    emit("first and last second:", len(answer["ends"]), "places")
    for passage in answer["passages"]:
        if passage["not known"]:
            place = f"{clock(passage['from'])} to {clock(passage['to'])}"
            emit(f"not known, {place}: {', '.join(passage['not known'])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Judge a cut of noise over a whole stem of a song. It "
            "asks every question of judge_cut.py passage by "
            "passage, so that each is judged by the noise of its "
            "own time, and names the time of each fault in the "
            "song. Beside that it asks what only a whole song can "
            "tell: noise that stays in a rest, a sound where the "
            "recording is muted, noise that jumps or clicks at a "
            "joint, noise that is louder or missing under the voice "
            "against the rests beside it, holes and where they are, "
            "and all of it in the first and the last second. What "
            "it cannot know in a passage it says. The middle of the "
            "two channels and, where they differ, the sides are "
            "judged apart."
        )
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("cleaned", type=Path)
    parser.add_argument(
        "--out", type=Path, help="write everything as JSON to this file"
    )
    args = parser.parse_args()
    told = judge_stem(args.recording, args.cleaned)
    for part, answer in told.items():
        emit("==", part)
        show(answer)
    if args.out:
        args.out.write_text(json.dumps(told, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
