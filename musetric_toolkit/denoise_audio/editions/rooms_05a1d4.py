# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as views

from musetric_toolkit.denoise_audio import noise_floor
from musetric_toolkit.denoise_audio.editions.rooms_0cc5de import (
    Windows,
    even_windows,
    in_octaves,
    row_of,
    silences_beside,
    tails_of,
    ways_of,
)
from musetric_toolkit.denoise_audio.editions.rooms_97a14f import closed_at
from musetric_toolkit.denoise_audio.editions.rooms_764d5a import Heard, Turned
from musetric_toolkit.denoise_audio.rooms import (
    AFTER_S,
    ALIKE_DB,
    AT_THE_FLOOR,
    DOWN_DB,
    EDGES_HZ,
    GAP_S,
    GAPS_LEAST,
    HOP,
    LOW_HZ,
    OCTAVES,
    OTHER_ROOM_DB,
    PLACES,
    SIZE,
    TOUCH_DB,
    TOUCH_FRAMES,
    TOUCH_LEAST,
    Room,
    bins_of,
    cells_of,
    clips_of,
    db,
    lowest_of,
    lows_under_singing,
    no_room,
    rooms_among,
    second_of,
    silences,
    states_of,
    told_of,
    with_the_lows,
)

CHANGES_DB = (-6.0, 4.0)


def lowest_over(
    windows: Windows,
    clip: tuple[int, int],
    tails: np.ndarray,
    room: np.ndarray,
    good: np.ndarray,
) -> np.ndarray | None:
    first, last = (round(second / windows.step) for second in clip)
    if last - first <= TOUCH_LEAST:
        return None
    level = views(windows.octaves[first:last], TOUCH_FRAMES, 0).mean(2)
    inside = views(windows.live[first:last] & ~tails[first:last], TOUCH_FRAMES).all(1)
    if inside.sum() < TOUCH_LEAST:
        return None
    chance = (
        2.33
        * 4.34
        * np.sqrt(
            windows.rate
            / ((EDGES_HZ[1:] - EDGES_HZ[:-1]) * (TOUCH_FRAMES * HOP + 0.4 * SIZE))
        )
    )
    return (np.quantile(db(level[inside]), 0.01, axis=0) + chance - room)[good]


def touched(
    windows: Windows,
    clip: tuple[int, int],
    tails: np.ndarray,
    room: np.ndarray,
    good: np.ndarray,
) -> int:
    over = lowest_over(windows, clip, tails, room, good)
    if over is None:
        return 0
    return (
        -1
        if np.median(over) < -OTHER_ROOM_DB
        else 1 if (np.abs(over) < TOUCH_DB).sum() >= OCTAVES else 0
    )


def heard_in(
    windows: Windows,
    clips: list[tuple[int, int]],
    tails: np.ndarray,
    at: np.ndarray,
    room: np.ndarray,
    rooms: list[Room],
    path: np.ndarray,
    before: np.ndarray,
) -> np.ndarray:
    own = [np.flatnonzero((at >= first) & (at < last)) for first, last in clips]
    first_of, last_of = (
        [int(room[one[end]]) if len(one) else -1 for one in own] for end in (0, -1)
    )
    known = before.copy()
    for index, clip in enumerate(clips):
        sides = {
            next((one for one in some if one >= 0), None)
            for some in (last_of[:index][::-1], first_of[index + 1 :])
        } - {None}
        if len(own[index]):
            known[slice(*clip)] = True
        elif sides and (
            not windows.sung[
                slice(*(round(second / windows.step) for second in clip))
            ].any()
        ):
            continue
        elif len(sides) == 2:
            known[slice(*clip)] = False
        elif sides:
            path[slice(*clip)] = (only := sides.pop())
            says = touched(windows, clip, tails, *rooms[only])
            known[slice(*clip)] = says > 0 or (
                says == 0 and before[slice(*clip)].mean() > 0.5
            )
    return known


def turned_down_by(
    windows: Windows, floors: np.ndarray, known: np.ndarray
) -> tuple[float, int] | None:
    second = np.minimum(windows.at.astype(int), len(floors) - 1)
    beside = np.flatnonzero(
        known[second]
        & ((windows.since + windows.until <= GAP_S) | (windows.since <= AFTER_S))
    )
    over, even, cells = (
        (windows.level - floors[second])[beside],
        windows.even[beside],
        cells_of(windows.at[beside]),
    )
    if len(np.unique(cells)) < GAPS_LEAST:
        return None
    middle = np.array(
        [lowest_of(row, good)[0] for row, good in zip(over, even, strict=False)]
    )
    lowest = np.array([middle[cells == cell].min() for cell in np.unique(cells)])
    if (lowest < DOWN_DB - 1).sum() > AT_THE_FLOOR * len(lowest):
        return None
    for centre, good, places in sorted(
        states_of(windows.at[beside], over, even), key=lambda state: -state[2]
    ):
        by, spread = lowest_of(centre, good)
        if (
            places >= GAPS_LEAST
            and good.sum() >= OCTAVES
            and (spread <= ALIKE_DB)
            and (by >= DOWN_DB)
        ):
            return (by, places)
    return None


def gate_heard(
    wave: np.ndarray, rate: int, windows: Windows, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    level = db(in_octaves(floors, rate))
    down = turned_down_by(windows, level, known)
    if not down:
        return None
    closed = closed_at(windows, level, down[0], len(wave))
    opened, lows = with_the_lows(
        floors * 10 ** (down[0] / 10),
        lows_under_singing(wave, rate, closed, len(floors)),
    )
    return Heard(
        floors,
        known,
        Turned(opened, closed),
        {
            "turned_down_by_db": round(down[0], 1),
            "places": down[1],
            "lows_db": lows,
            "changed": True,
        },
    )


def raised_to(
    row: np.ndarray,
    room: Room,
    windows: Windows,
    here: np.ndarray,
    floors: np.ndarray,
    level: np.ndarray,
    told: np.ndarray,
    only_tails: bool,
) -> tuple[np.ndarray, np.ndarray]:
    made, raised, bins, near = (
        floors.copy(),
        np.zeros(len(floors), bool),
        bins_of(room[1], windows.rate),
        second_of(windows.at[here], len(floors)),
    )
    for one in range(len(floors)):
        beside, away = (
            here[near == one],
            float(np.median((room[0] - level[one])[room[1]])),
        )
        stands = (
            len(beside)
            and abs(
                np.ma.median(
                    np.ma.masked_array(
                        windows.level[beside] - level[one], ~windows.even[beside]
                    )
                )
            )
            <= CHANGES_DB[1]
        )
        if not told[one] or (
            not stands
            and (
                not (-np.inf if only_tails else CHANGES_DB[0]) <= away <= CHANGES_DB[1]
            )
        ):
            made[one], raised[one] = (
                np.where(bins, row, floors[one]) if told[one] else row,
                True,
            )
    return (made, raised)


def goes_lower(
    windows: Windows,
    clips: list[tuple[int, int]],
    room: Room,
    first: int,
    last: int,
    raised_by_db: float | None,
) -> np.ndarray:
    under = (
        min(OTHER_ROOM_DB, raised_by_db / 2)
        if raised_by_db and raised_by_db > 0
        else OTHER_ROOM_DB
    )
    tails, inside = (
        tails_of(windows, silences_beside(windows, *room)),
        [
            (max(first, begins), min(last, ends))
            for begins, ends in clips
            if min(last, ends) > max(first, begins)
        ],
    )
    says = [
        (
            None
            if (over := lowest_over(windows, clip, tails, *room)) is None
            else bool(np.median(over) < -under)
        )
        for clip in inside
    ]
    mostly = says.count(True) > says.count(False)
    return np.concatenate(
        [
            np.full(clip[1] - clip[0], mostly if one is None else one)
            for clip, one in zip(inside, says, strict=False)
        ]
    )


def floors_of_rooms(
    wave: np.ndarray,
    windows: Windows,
    kept: np.ndarray,
    rooms: list[Room],
    floors: np.ndarray,
    told: np.ndarray,
    known: np.ndarray,
) -> Heard:
    count, rate, level, quiet = (
        len(floors),
        windows.rate,
        db(in_octaves(floors, windows.rate)),
        silences(windows.live, windows.step),
    )
    path, own = ways_of(windows, kept, rooms, quiet, count)
    second, clips, tails = (
        second_of(windows.at[own], count),
        clips_of(quiet, windows.step, count),
        tails_of(windows, quiet),
    )
    in_tail = tails[np.minimum((windows.at / windows.step).astype(int), len(tails) - 1)]
    heard, made, raised, parts = (
        heard_in(
            windows, clips, tails, windows.at[own], path[second], rooms, path, told
        ),
        floors.copy(),
        np.zeros(count, bool),
        [],
    )

    def within(first, last):
        return own[(second >= first) & (second < last)]

    def places_in(here):
        return len(np.unique(cells_of(windows.at[here])))

    borders = np.r_[0, np.flatnonzero(np.diff(path)) + 1, count]
    for first, last in itertools.pairwise(borders):
        room, here, inside = (
            rooms[path[first]],
            within(first, last),
            np.arange(first, last),
        )
        parts.append(
            told_of(room, first, last, places_in(here), level[inside[known[inside]]])
        )
        if places_in(here) < PLACES:
            heard[inside] &= told[inside]
            continue
        lower = goes_lower(
            windows, clips, room, first, last, parts[-1]["over_the_floor_db"]
        )
        if lower.any():
            parts[-1]["goes_lower_s"] = int(lower.sum())
            heard[inside[lower]] &= told[inside[lower]]
            higher_than = np.median((room[0] - level[inside])[:, room[1]], 1) > 0
            lower &= higher_than | ~told[inside]
        inside = inside[heard[inside] & ~lower]
        new, higher = raised_to(
            row_of(wave, rate, windows, here, room[1]),
            room,
            windows,
            here,
            floors,
            level,
            told,
            bool(in_tail[here].all()),
        )
        made[inside], raised[inside] = (new[inside], higher[inside])
    low = round(LOW_HZ * noise_floor.SIZE / rate)
    for first, last in clips:
        here, inside = (within(first, last), np.arange(first, last))
        if raised[inside].any() and places_in(here) >= PLACES:
            made[inside[raised[inside]], :low] = row_of(
                wave,
                rate,
                windows,
                here,
                rooms[path[second_of(windows.at[here[:1]], count)[0]]][1],
            )[:low]
    lows = None
    if raised.any():
        opened, lows = with_the_lows(made, lows_under_singing(wave, rate, None, count))
        made[raised] = opened[raised]
    return Heard(
        made,
        (told | raised) & heard,
        None,
        {"parts": parts, "changed": True, "lows_db": lows},
    )


def rooms_heard(
    wave: np.ndarray, rate: int, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    wave = np.asarray(wave, np.float32)
    wave = wave[:, None] if wave.ndim == 1 else wave
    windows = even_windows(wave, rate)
    if windows is None:
        return None
    floors, known = (np.array(floors, np.float32), np.array(known, bool))
    if gate := gate_heard(wave, rate, windows, floors, known):
        return gate
    told = known & ~no_room(db(in_octaves(floors, rate)), windows.loud_db, rate)
    kept = np.flatnonzero(
        windows.still & ~no_room(windows.level, windows.loud_db, rate)
    )
    rooms = (
        rooms_among(
            states_of(windows.at[kept], windows.level[kept], windows.even[kept]),
            windows.loud_db,
            rate,
        )
        if len(kept)
        else []
    )
    heard = (
        floors_of_rooms(wave, windows, kept, rooms, floors, told, known)
        if rooms
        else Heard(floors, told, None, {"parts": [], "lows_db": None})
    )
    return Heard(
        heard.floors,
        heard.known,
        None,
        {
            **heard.told,
            "changed": bool(
                (heard.known != known).any() or (heard.floors != floors).any()
            ),
        },
    )
