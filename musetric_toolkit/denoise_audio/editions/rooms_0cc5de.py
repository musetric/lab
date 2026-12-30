# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as views

from musetric_toolkit.denoise_audio import noise_floor
from musetric_toolkit.denoise_audio.rooms import (
    A_BIT_LOUDER_DB,
    AFTER_S,
    AGAINST,
    AGREES_DB,
    ALIKE_DB,
    AT_AN_END_DB,
    AT_THE_FLOOR,
    BESIDE_SILENCE_S,
    CELL_S,
    CHANCE_OF_AN_OCTAVE_DB,
    CHANGES_DB,
    DOWN_DB,
    EDGES_HZ,
    EVEN_DB,
    EVEN_SIGMAS,
    FRAMES,
    GAP_S,
    GAPS_LEAST,
    HEARD_POWER,
    HOP,
    LOW_HZ,
    NEAR_S,
    NOISE_LIKE_DB,
    OCTAVES,
    OPENS_FRAMES,
    OPENS_FROM_OCTAVE,
    OPENS_IN,
    OTHER_ROOM_DB,
    PLACES,
    QUIET_SHARE,
    ROOM_ALONE_DB,
    SILENT_UNDER_DB,
    SIZE,
    STEP,
    SURE_CELLS,
    TOUCH_DB,
    TOUCH_FRAMES,
    TOUCH_LEAST,
    UNDER_LOUD_DB,
    WIDE_HZ,
    Heard,
    Room,
    Turned,
    agrees,
    between,
    bins_of,
    cells_of,
    clips_of,
    db,
    gliding,
    lasting,
    lowest_of,
    lows_under_singing,
    moved_by,
    nearest_told,
    no_room,
    over_its_log_mean,
    path_through,
    places_apart,
    powers,
    rooms_among,
    second_of,
    silences,
    spectrum_of,
    stands_still,
    states_of,
    told_of,
    with_the_lows,
)


@dataclass
class Windows:
    at: np.ndarray
    level: np.ndarray
    even: np.ndarray
    since: np.ndarray
    until: np.ndarray
    step: float
    live: np.ndarray
    octaves: np.ndarray
    still: np.ndarray
    sung: np.ndarray
    loud_db: float
    rate: int


def in_octaves(power: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.arange(power.shape[1]) * rate / 2 / (power.shape[1] - 1)
    edges = np.searchsorted(hertz, np.minimum(EDGES_HZ, rate / 2))
    return np.stack(
        [
            power[:, low : max(high, low + 1)].mean(1)
            for low, high in itertools.pairwise(edges)
        ],
        1,
    )


def even_windows(wave: np.ndarray, rate: int) -> Windows | None:
    if len(wave) < SIZE + 4 * FRAMES * HOP:
        return None
    power, step, half = (powers(wave, SIZE, HOP), HOP / rate, FRAMES // 2)
    octaves, hertz = (in_octaves(power, rate), np.arange(SIZE // 2 + 1) * rate / SIZE)
    heard = (
        np.square(wave[: len(wave) // HOP * HOP]).mean(1).reshape(-1, HOP).mean(1)
        > HEARD_POWER
    )
    live = views(heard, SIZE // HOP).all(1)[: len(octaves)]
    wide = db(power[:, (hertz >= WIDE_HZ[0]) & (hertz < WIDE_HZ[1])].sum(1))
    if not live.any():
        return None
    loud = float(np.percentile(wide[live], 95))
    sung = wide > loud - UNDER_LOUD_DB
    means = views(octaves, half, 0).mean(2)
    first, second = (means[:-half][::STEP], means[half:][::STEP])
    chance = 4.34 * np.sqrt(
        2 / ((EDGES_HZ[1:] - EDGES_HZ[:-1]) * (half * HOP + 0.4 * SIZE) / rate)
    )
    even = np.abs(db(second) - db(first)) < np.maximum(EVEN_DB, EVEN_SIGMAS * chance)
    at, marks = (np.arange(len(first)) * STEP, np.flatnonzero(sung))
    left, right = (
        marks[np.clip(np.searchsorted(marks, at) - less, 0, len(marks) - 1)]
        for less in (1, 0)
    )
    since, until = (
        np.where(left < at, (at - left) * step, np.inf),
        np.where(right >= at, (right - at - FRAMES) * step, np.inf),
    )
    calm, level = (
        views(live & ~sung, FRAMES).all(1)[::STEP][: len(first)],
        db((first + second) / 2),
    )
    kept = np.flatnonzero(calm & (even.sum(1) >= OCTAVES))
    even[kept] &= over_its_log_mean(wave, at[kept] * HOP, rate) < NOISE_LIKE_DB
    kept = kept[even[kept].sum(1) >= OCTAVES]
    return Windows(
        at[kept] * step,
        level[kept],
        even[kept],
        since[kept],
        until[kept],
        step,
        live,
        octaves,
        stands_still(level, even, calm)[kept],
        sung,
        loud,
        rate,
    )


def silences_beside(
    windows: Windows, room: np.ndarray, good: np.ndarray
) -> list[tuple[int, int]]:
    level = db(
        views(
            np.pad(windows.octaves, ((0, TOUCH_FRAMES - 1), (0, 0)), mode="edge"),
            TOUCH_FRAMES,
            0,
        ).mean(2)
    )
    edited = no_room(level, windows.loud_db, windows.rate) | (
        np.median((level - room)[:, good], 1) < -SILENT_UNDER_DB
    )
    return silences(windows.live[: len(level)] & ~edited, windows.step)


def supports(
    windows: Windows,
    kept: np.ndarray,
    rooms: list[Room],
    quiet: list[tuple[int, int]],
    count: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    at, level, even = (windows.at[kept], windows.level[kept], windows.even[kept])
    cells, score, said = (cells_of(at), np.zeros((count, len(rooms))), [])
    before = np.array([first * windows.step for first, _ in quiet] + [np.inf])
    fades = before[np.searchsorted(before, at)] - at < BESIDE_SILENCE_S
    for index, (centre, known) in enumerate(rooms):
        both = even & known
        near = (
            ((np.abs(level - centre) <= 1.5 * AGREES_DB) & both).sum(1)
            >= np.minimum(OCTAVES, both.sum(1))
        ) & (both.sum(1) >= 3)
        over = np.array(
            [
                np.median(row[good]) if good.any() else 0
                for row, good in zip(level - centre, both, strict=False)
            ]
        )
        under = (((level < centre - 2 * AGREES_DB) & both).sum(1) >= 3) & ~near
        for cell in np.unique(cells):
            here = np.flatnonzero((cells == cell) & ~(under & fades))
            if len(here):
                lowest = here[over[here].argmin()]
                score[min(int((cell + 0.5) * CELL_S), count - 1), index] += (
                    1.0 if near[lowest] else -AGAINST if under[lowest] else 0.0
                )
        said.append(near)
    return (score, said)


def moments_of(
    windows: Windows,
    clip: tuple[int, int],
    tails: np.ndarray,
    room: np.ndarray,
    good: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    first, last = (
        min(round(second / windows.step), len(windows.octaves)) for second in clip
    )
    if last - first <= TOUCH_LEAST:
        return None
    inside = np.flatnonzero(
        views(windows.live[first:last] & ~tails[first:last], TOUCH_FRAMES).all(1)
    )
    if len(inside) < TOUCH_LEAST:
        return None
    chance = (
        2.33
        * 4.34
        * np.sqrt(
            windows.rate
            / ((EDGES_HZ[1:] - EDGES_HZ[:-1]) * (TOUCH_FRAMES * HOP + 0.4 * SIZE))
        )
    )
    level = db(views(windows.octaves[first:last], TOUCH_FRAMES, 0).mean(2)[inside])
    return ((first + inside) * windows.step, (level + chance - room)[:, good])


def lowest_over(
    windows: Windows,
    clip: tuple[int, int],
    tails: np.ndarray,
    room: np.ndarray,
    good: np.ndarray,
) -> np.ndarray | None:
    moments = moments_of(windows, clip, tails, room, good)
    return None if moments is None else np.quantile(moments[1], 0.01, axis=0)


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


def tails_of(windows: Windows, quiet: list[tuple[int, int]]) -> np.ndarray:
    tails = np.zeros(len(windows.live), bool)
    for first, last in [*quiet, (len(tails), len(tails))]:
        sung = np.flatnonzero(windows.sung[:first])
        tails[sung[-1] if len(sung) else 0 : last] = True
    return tails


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


def row_of(
    wave: np.ndarray, rate: int, windows: Windows, here: np.ndarray, good: np.ndarray
) -> np.ndarray:
    level, mean = (
        windows.level[here],
        db(np.mean(10 ** (windows.level[here] / 10), 0)),
    )
    middle = np.ma.median(np.ma.masked_array(level, ~windows.even[here]), 0).filled(
        np.inf
    )
    less = np.where(
        good,
        np.minimum(middle - mean, 0),
        np.quantile(level, QUIET_SHARE, axis=0) - mean,
    )
    return spectrum_of(wave, rate, windows.at[here], windows.step) * 10 ** (
        bins_of(less, rate) / 10
    )


def turned_down_by(
    wave: np.ndarray, windows: Windows, floors: np.ndarray, known: np.ndarray
) -> tuple[float, int] | None:
    second = np.minimum(windows.at.astype(int), len(floors) - 1)
    near_singing = (windows.since + windows.until <= GAP_S) | (windows.since <= AFTER_S)
    beside, away = (
        np.flatnonzero(known[second] & here) for here in (near_singing, ~near_singing)
    )
    shut = [
        lowest_of(row, good)[0] < DOWN_DB / 2
        for row, good in zip(
            (windows.level - floors[second])[away], windows.even[away], strict=False
        )
    ]
    if len(np.unique(cells_of(windows.at[away])[shut])) < PLACES:
        return None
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


def octaves_over(windows: Windows, floors: np.ndarray, frames: int) -> np.ndarray:
    second = np.minimum(
        (np.arange(len(windows.octaves)) * windows.step).astype(int), len(floors) - 1
    )
    level = np.stack(
        [
            np.convolve(row, np.ones(frames) / frames, "same")
            for row in windows.octaves.T
        ],
        1,
    )
    return 10 * np.log10(level + 1e-20) - floors[second]


def opening_at(
    windows: Windows, floors: np.ndarray, down_db: float, length: int
) -> np.ndarray:
    over = octaves_over(windows, floors, OPENS_FRAMES)[:, OPENS_FROM_OCTAVE:]
    lowest, apart = (over.min(1) + CHANCE_OF_AN_OCTAVE_DB, np.ptp(over, axis=1))
    near, far = (min(AT_AN_END_DB[0], down_db / 6), min(AT_AN_END_DB[1], down_db / 2))
    opened = np.interp(
        lowest,
        (near, far, down_db - far, down_db - near),
        (0, far, down_db - far, down_db),
    )
    alone = np.interp(apart, ROOM_ALONE_DB, (1, 0)) * np.minimum(opened / far, 1)
    opened = np.minimum(opened + alone * apart, down_db)
    for first, last in noise_floor.runs_of(opened > 0):
        if opened[first:last].max() < down_db / 2:
            opened[first:last] = 0
    return np.interp(
        np.arange(length),
        np.arange(len(opened)) * HOP + SIZE // 2,
        opened / down_db * (OPENS_IN - 1),
    ).astype(np.float32)


def gate_heard(
    wave: np.ndarray, rate: int, windows: Windows, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    level = db(in_octaves(floors, rate))
    down = turned_down_by(wave, windows, level, known)
    if not down:
        return None
    opening = opening_at(windows, level, down[0], len(wave))
    opened, lows = with_the_lows(
        floors * 10 ** (down[0] / 10),
        lows_under_singing(
            wave, rate, np.clip(OPENS_IN - 1 - opening, 0, 1), len(floors)
        ),
    )
    between = np.stack(
        [floors ** (1 - share) * opened**share for share in np.linspace(0, 1, OPENS_IN)]
    )
    return Heard(
        floors,
        known,
        Turned(between, opening),
        {
            "turned_down_by_db": round(down[0], 1),
            "places": down[1],
            "lows_db": lows,
            "changed": True,
        },
    )


def ways_of(
    windows: Windows,
    kept: np.ndarray,
    rooms: list[Room],
    quiet: list[tuple[int, int]],
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    silent = np.zeros(count, bool)
    for first, last in quiet:
        silent[int(first * windows.step) : int(last * windows.step) + 2] = True
    score, near = supports(windows, kept, rooms, quiet, count)
    path = path_through(score, silent)
    return (
        path,
        kept[
            np.stack(near)[
                path[second_of(windows.at[kept], count)], np.arange(len(kept))
            ]
        ],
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
    octaves, most = (
        np.arange(len(room[1])),
        db(in_octaves(row[None], windows.rate))[0],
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
            beside_it = np.interp(
                octaves, np.flatnonzero(room[1]), (room[0] - level[one])[room[1]]
            )
            moved = floors[one] * 10 ** (
                bins_of(
                    np.minimum(beside_it, np.maximum(most - level[one], 0)),
                    windows.rate,
                )
                / 10
            )
            made[one], raised[one] = (
                np.where(bins, row, moved) if told[one] else row,
                True,
            )
    return (made, raised)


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
            middle = np.median(over, 1)
            goes_under = lasting(at, middle < -under, windows.step)
            share = between(
                np.arange(begins, ends),
                heard_at[(heard_at >= begins) & (heard_at < ends)],
                at[goes_under],
                np.clip(
                    1 + middle[goes_under] / max(raised_by_db, noise_floor.TINY), 0, 1
                ),
            )
            share[over_db[begins - first : ends - first] > A_BIT_LOUDER_DB] = 0
        shares.append(share)
    return np.concatenate(shares)


def as_the_nearest_rests(
    floors: np.ndarray,
    windows: Windows,
    own: np.ndarray,
    path: np.ndarray,
    share: np.ndarray,
) -> np.ndarray:
    made, level, second = (
        floors.copy(),
        db(in_octaves(floors, windows.rate)),
        second_of(windows.at[own], len(floors)),
    )
    _, inside, counts = np.unique(
        cells_of(windows.at[own]), return_inverse=True, return_counts=True
    )
    for one in np.flatnonzero(share >= 0):
        weights = (
            np.exp(-np.abs(windows.at[own] - one - 0.5) / NEAR_S)
            / counts[inside]
            * (path[second] == path[one])
        )
        even = weights[:, None] * windows.even[own]
        known = even.sum(0) >= 0.4 * weights.sum()
        if known.sum() < 3 or not weights.sum():
            continue
        apart = (
            (even * (windows.level[own] - level[one])).sum(0)[known]
            / even.sum(0)[known]
            * weights.sum()
            / (weights.sum() + SURE_CELLS)
        )
        made[one] = floors[one] * moved_by(
            np.interp(
                np.arange(len(known)),
                np.flatnonzero(known),
                np.where(apart > 0, apart * share[one], apart),
            ),
            windows.rate,
        )
    return made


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
    share, nearest = (np.zeros(count), np.full(count, -1.0))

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
        nearest[inside[heard[inside]]] = held[heard[inside]]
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
        nearest[raised & (share[:, 0] < 1)] = 0
    made = as_the_nearest_rests(made, windows, own, path, nearest)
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
