# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from musetric_toolkit.denoise_audio import noise_floor
from musetric_toolkit.denoise_audio.editions.rooms_0cc5de import (
    Windows,
    even_windows,
    heard_in,
    in_octaves,
    lowest_over,
    moments_of,
    octaves_over,
    row_of,
    silences_beside,
    tails_of,
    ways_of,
)
from musetric_toolkit.denoise_audio.rooms import (
    A_BIT_LOUDER_DB,
    AFTER_S,
    ALIKE_DB,
    AT_THE_FLOOR,
    CHANGES_DB,
    DOWN_DB,
    GAP_S,
    GAPS_LEAST,
    HOP,
    LOW_HZ,
    OCTAVES,
    OTHER_ROOM_DB,
    PLACES,
    SIZE,
    Room,
    agrees,
    bins_of,
    cells_of,
    clips_of,
    db,
    gliding,
    lowest_of,
    lows_under_singing,
    nearest_told,
    no_room,
    places_apart,
    rooms_among,
    second_of,
    silences,
    states_of,
    told_of,
    with_the_lows,
)

CLOSED_DB, CLOSED_FRAMES, OPEN_FRAMES = ((2.0, 5.0), 5, 11)


@dataclass(frozen=True)
class Turned:
    floors: np.ndarray
    closed: np.ndarray


@dataclass
class Heard:
    floors: np.ndarray
    known: np.ndarray
    turned: Turned | None
    told: dict = field(default_factory=dict)


def turned_down_by(
    wave: np.ndarray, windows: Windows, floors: np.ndarray, known: np.ndarray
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
    if places_apart(wave, windows.rate, windows.at[beside]) < GAPS_LEAST:
        return None
    middle = np.array(
        [lowest_of(row, good)[0] for row, good in zip(over, even, strict=False)]
    )
    lowest = np.array([middle[cells == cell].min() for cell in np.unique(cells)])
    if (lowest < DOWN_DB - 1).sum() > AT_THE_FLOOR * len(lowest):
        return None
    for centre, good, _ in sorted(
        states_of(windows.at[beside], over, even), key=lambda state: -state[2]
    ):
        places = places_apart(
            wave, windows.rate, windows.at[beside][agrees(over, even, centre, good)]
        )
        by, spread = lowest_of(centre, good)
        if (
            places >= GAPS_LEAST
            and good.sum() >= OCTAVES
            and (spread <= ALIKE_DB)
            and (by >= DOWN_DB)
        ):
            return (by, places)
    return None


def closed_at(
    windows: Windows, floors: np.ndarray, down_db: float, length: int
) -> np.ndarray:
    as_loud_as_open = (
        np.sort(octaves_over(windows, floors, OPEN_FRAMES), 1)[:, 1]
        > down_db - ALIKE_DB
    )
    beside_open = (
        np.convolve(
            as_loud_as_open, np.ones(2 * round(AFTER_S / windows.step) + 1), "same"
        )
        > 0.5
    )
    over = np.where(
        beside_open, np.median(octaves_over(windows, floors, CLOSED_FRAMES), 1), 0.0
    )
    near, far = (min(CLOSED_DB[0], down_db / 4), min(CLOSED_DB[1], down_db / 2))
    share = np.convolve(
        np.clip((far - over) / (far - near), 0, 1),
        np.ones(CLOSED_FRAMES) / CLOSED_FRAMES,
        "same",
    )
    return np.interp(
        np.arange(length), np.arange(len(share)) * HOP + SIZE // 2, share
    ).astype(np.float32)


def gate_heard(
    wave: np.ndarray, rate: int, windows: Windows, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    level = db(in_octaves(floors, rate))
    down = turned_down_by(wave, windows, level, known)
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


def between(
    second: np.ndarray, room_at: np.ndarray, lower_at: np.ndarray
) -> np.ndarray:
    lower = np.unique(lower_at.astype(int))
    room = np.setdiff1d(room_at.astype(int), lower)
    if not len(room):
        return np.zeros(len(second))
    order = np.argsort(at := np.r_[room, lower])
    return np.interp(
        second, at[order], np.r_[np.ones(len(room)), np.zeros(len(lower))][order]
    )


def share_of_the_room(
    windows: Windows,
    clips: list[tuple[int, int]],
    room: Room,
    first: int,
    last: int,
    over_db: np.ndarray,
    raised_by_db: float | None,
    heard_at: np.ndarray,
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
    mostly, shares = (says.count(True) > says.count(False), [])
    for (begins, ends), lower in zip(inside, says, strict=False):
        share = np.full(
            ends - begins, 0.0 if (mostly if lower is None else lower) else 1.0
        )
        if lower and raised_by_db is not None and (raised_by_db <= A_BIT_LOUDER_DB):
            at, over = moments_of(windows, (begins, ends), tails, *room)
            share = between(
                np.arange(begins, ends),
                heard_at[(heard_at >= begins) & (heard_at < ends)],
                at[np.median(over, 1) < -under],
            )
            share[over_db[begins - first : ends - first] > A_BIT_LOUDER_DB] = 0
        shares.append(share)
    return np.concatenate(shares)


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
    share = np.zeros(count)

    def within(first, last):
        return own[(second >= first) & (second < last)]

    def places_in(here):
        return places_apart(wave, rate, windows.at[here])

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
        over_db = np.median((room[0] - level[inside])[:, room[1]], 1)
        held = share_of_the_room(
            windows,
            clips,
            room,
            first,
            last,
            over_db,
            parts[-1]["over_the_floor_db"],
            windows.at[here],
        )
        if (held < 1).any():
            parts[-1]["goes_lower_s"] = int((held < 1).sum())
            held = np.where(
                told[inside], np.where(over_db > 0, held, 1.0), np.round(held)
            )
            heard[inside[(held == 0) & ~told[inside]]] = False
        holds = heard[inside] & (held > 0)
        inside, held = (inside[holds], held[holds])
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
        made[inside], raised[inside], share[inside] = (
            new[inside],
            higher[inside],
            held * higher[inside],
        )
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
        near, middle = (
            nearest_told(told, clips),
            lambda rows: np.median(db(in_octaves(rows, rate)), 1),
        )
        before = np.where(
            (raised & (near >= 0))[:, None], floors[np.maximum(near, 0)], floors
        )
        low_db, high_db = (middle(before), middle(opened))
        louder = raised & (near >= 0) & (high_db > low_db)
        share = gliding(
            np.where(raised & ~louder, 1.0, share),
            low_db,
            high_db,
            louder,
            told | raised,
            clips,
        )[:, None]
        made[raised] = (
            np.maximum(before, noise_floor.TINY) ** (1 - share)
            * np.maximum(opened, noise_floor.TINY) ** share
        )[raised]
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
