# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as views

from musetric_toolkit.denoise_audio import noise_floor as nf

SIZE, HOP, AT_ONCE = 1024, 256, 4096
EDGES_HZ = 125 * 2.0 ** np.arange(8)
FINE_EDGES_HZ = np.r_[62.5, EDGES_HZ]
WIDE_HZ, UNDER_LOUD_DB, HEARD_POWER = (200.0, 8000.0), 25.0, 1e-13
FRAMES, STEP, EVEN_DB, EVEN_SIGMAS, NEXT, STILL_DB = 10, 2, 1.5, 1.7, 7, 1.5
FLAT_DB, FLAT_UNDER_DB, BITS_DB, FARTHEST_DB, HUMP_DB = 4.0, -118.0, -160.0, 88.0, 3.0
NOISE_LIKE_DB = np.array([6.0, 5.2, 4.6, 4.3, 4.0, 4.0, 6.0])
AGREES_DB, OCTAVES, TRIED, ROUNDS = (
    np.array([3.0, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0]),
    4,
    600,
    4,
)
CELL_S, PLACES, STATES, OTHER_ROOM_DB = 0.2, 3, 12, 4.0
APART_S, COPY_S, COPY_HZ, COPY_LIKE, COPIES_AMONG = 0.5, 0.4, (500.0, 8000.0), 0.25, 40
SILENCE_S, BESIDE_SILENCE_S = 0.1, 0.5
AGAINST, MOVES, MOVES_AT_SILENCE = 2.0, 8.0, 1.0
LONG, LONG_LEAST, SHORT_OCTAVE = nf.SIZE, 12, 1 / 4
CHANGES_DB, A_BIT_LOUDER_DB, GLIDE_S = (-6.0, 4.0), 6.0, 3
LOW_HZ, QUIET_SHARE = 125.0, 0.25
LOWS_TO_HZ, LOWEST_VOICE_HZ, VOICE_TO_HZ, SUNG_DB, PARTIAL_DB, BESIDE_BINS = (
    250.0,
    75.0,
    1000.0,
    30.0,
    25.0,
    4,
)
LOWS_S, LOWS_LEAST, LOWS_SHARE, LOWS_AT, LOWS_STEADY_DB, OPEN = (
    8,
    60,
    0.4,
    (0.2, 0.35, 0.5),
    4.0,
    0.05,
)
TOUCH_FRAMES, TOUCH_LEAST, TOUCH_DB, SILENT_UNDER_DB = 4, 40, 3.5, 20.0
GAP_S, AFTER_S, GAPS_LEAST, DOWN_DB, ALIKE_DB, AT_THE_FLOOR = (
    0.4,
    0.15,
    5,
    5.0,
    5.0,
    0.1,
)
(
    OPENS_IN,
    OPENS_FRAMES,
    OPENS_FROM_OCTAVE,
    CHANCE_OF_AN_OCTAVE_DB,
    AT_AN_END_DB,
    ROOM_ALONE_DB,
) = (5, 11, 2, 1.0, (1.0, 3.0), (3.5, 6.0))
NEAR_S, SURE_CELLS = 8.0, 0.5
OVER_DB, BESIDE_S, STANDS_S = 3.0, 30.0, 1.5
HIGHER_DB, CLEARLY_DB, SAME_LEVEL_DB, SAME_LEAST = 1.0, 1.5, 2.0, 2
Room = tuple[np.ndarray, np.ndarray]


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
    evenly: bool = True


@dataclass(frozen=True)
class Turned:
    floors: np.ndarray
    opening: np.ndarray


@dataclass
class Heard:
    floors: np.ndarray
    known: np.ndarray
    turned: Turned | None
    told: dict = field(default_factory=dict)


def db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + 1e-20)


def powers(wave: np.ndarray, size: int, hop: int) -> np.ndarray:
    shape, out = np.hanning(size + 1)[:-1].astype(np.float32), 0
    channels = (
        wave[:, :1]
        if wave.shape[1] == 2 and np.array_equal(wave[:, 0], wave[:, 1])
        else wave
    )
    for channel in channels.T:
        cut = views(channel, size)[::hop]
        out = out + np.concatenate(
            [
                np.abs(np.fft.rfft(cut[at : at + AT_ONCE] * shape)) ** 2
                for at in range(0, len(cut), AT_ONCE)
            ]
        )
    return out / channels.shape[1] * 2 / (nf.SIZE * np.square(shape).sum())


def in_octaves(
    power: np.ndarray, rate: int, edges_hz: np.ndarray = EDGES_HZ
) -> np.ndarray:
    hertz = np.arange(power.shape[1]) * rate / 2 / (power.shape[1] - 1)
    edges = np.searchsorted(hertz, np.minimum(edges_hz, rate / 2))
    return np.stack(
        [
            power[:, low : max(high, low + 1)].mean(1)
            for low, high in itertools.pairwise(edges)
        ],
        1,
    )


def seen_through(floors: np.ndarray, size: int) -> np.ndarray:
    lobe = np.abs(np.fft.fft(np.hanning(size + 1)[:-1], nf.SIZE)) ** 2
    both = np.concatenate([floors, floors[:, -2:0:-1]], 1)
    seen = np.fft.irfft(
        np.fft.rfft(both, axis=1) * np.fft.rfft(lobe / lobe.sum()), nf.SIZE, axis=1
    )
    return np.maximum(seen[:, : nf.BINS], 0)


def seen_in_octaves(floors: np.ndarray, rate: int) -> np.ndarray:
    return in_octaves(seen_through(floors, SIZE)[:, :: nf.SIZE // SIZE], rate)


def level_of(floors: np.ndarray, windows: Windows) -> np.ndarray:
    return db((seen_in_octaves if windows.evenly else in_octaves)(floors, windows.rate))


def over_its_log_mean(wave: np.ndarray, first: np.ndarray, rate: int) -> np.ndarray:
    size, rows = (FRAMES - 1) * HOP + SIZE, []
    shape, edges = np.hanning(size + 1)[:-1].astype(np.float32), np.searchsorted(
        np.arange(size // 2 + 1) * rate / size, np.minimum(EDGES_HZ, rate / 2)
    )
    for at in range(0, len(first), AT_ONCE):
        cut = np.stack([wave[one : one + size] for one in first[at : at + AT_ONCE]])
        power = (np.abs(np.fft.rfft(cut * shape[:, None], axis=1)) ** 2).mean(2) + 1e-30
        logs = 10 * np.log10(power)
        rows.append(
            np.stack(
                [
                    10 * np.log10(power[:, low:high].mean(1))
                    - logs[:, low:high].mean(1)
                    for low, high in itertools.pairwise(edges)
                ],
                1,
            )
        )
    return np.concatenate(rows) if rows else np.zeros((0, len(EDGES_HZ) - 1))


def stands_still(level: np.ndarray, even: np.ndarray, calm: np.ndarray) -> np.ndarray:
    beside, still = np.zeros(len(level), bool), np.zeros(len(level), bool)
    for away in (-NEXT, NEXT):
        there = np.arange(len(level)) + away
        inside = (there >= 0) & (there < len(level))
        there = np.clip(there, 0, len(level) - 1)
        here = inside & calm[there]
        moves = np.ma.median(np.ma.masked_array(level[there] - level, ~even), 1).filled(
            0.0
        )
        beside |= here
        still |= here & (np.abs(moves) < STILL_DB)
    return still | ~beside


def even_windows(wave: np.ndarray, rate: int) -> Windows | None:
    if len(wave) < SIZE + 4 * FRAMES * HOP:
        return None
    power, step, half = powers(wave, SIZE, HOP), HOP / rate, FRAMES // 2
    octaves, hertz = in_octaves(power, rate), np.arange(SIZE // 2 + 1) * rate / SIZE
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
    first, second = means[:-half][::STEP], means[half:][::STEP]
    chance = 4.34 * np.sqrt(
        2 / ((EDGES_HZ[1:] - EDGES_HZ[:-1]) * (half * HOP + 0.4 * SIZE) / rate)
    )
    even = np.abs(db(second) - db(first)) < np.maximum(EVEN_DB, EVEN_SIGMAS * chance)
    at, marks = np.arange(len(first)) * STEP, np.flatnonzero(sung)
    left, right = (
        marks[np.clip(np.searchsorted(marks, at) - less, 0, len(marks) - 1)]
        for less in (1, 0)
    )
    since, until = np.where(left < at, (at - left) * step, np.inf), np.where(
        right >= at, (right - at - FRAMES) * step, np.inf
    )
    calm, level = views(live & ~sung, FRAMES).all(1)[::STEP][: len(first)], db(
        (first + second) / 2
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


def flat(level: np.ndarray) -> np.ndarray:
    high = level[..., 3:6].mean(-1)
    return (level[..., :2].max(-1) < high + FLAT_DB) & (high < FLAT_UNDER_DB)


def humped(level: np.ndarray) -> np.ndarray:
    lowest = np.minimum.accumulate(level[..., 1:5], -1)
    return (level[..., 2:6] > lowest + HUMP_DB).any(-1)


def no_room(level: np.ndarray, loud_db: float, rate: int) -> np.ndarray:
    middle = slice(1, 6)
    bins = (np.minimum(EDGES_HZ[1:], rate / 2) - EDGES_HZ[:-1])[middle] * SIZE / rate
    return (
        flat(level)
        | (level.min(-1) < BITS_DB)
        | (
            10 * np.log10((10 ** (level[..., middle] / 10) * bins).sum(-1) + 1e-20)
            < loud_db - FARTHEST_DB
        )
    )


def stands_over(level: np.ndarray, other: np.ndarray) -> np.ndarray:
    over = (level - other)[..., 1:] >= OVER_DB
    return (over[..., :-1] & over[..., 1:]).any(-1)


def rests_of(
    windows: Windows, kept: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cells, inside = np.unique(cells_of(windows.at[kept]), return_inverse=True)
    level = np.stack(
        [np.median(windows.level[kept[inside == one]], 0) for one in range(len(cells))]
    )
    between, sounds = np.zeros(len(cells), int), windows.sung | ~windows.live
    for one in range(1, len(cells)):
        between[one] = (
            between[one - 1]
            + sounds[
                round((cells[one - 1] + 0.5) * CELL_S / windows.step) : round(
                    (cells[one] + 0.5) * CELL_S / windows.step
                )
            ].any()
        )
    return cells, inside, level, between


def over_the_rests_beside(windows: Windows, kept: np.ndarray) -> np.ndarray:
    cells, inside, level, between = rests_of(windows, kept)
    alike = ~stands_over(level[:, None], level[None]) & ~stands_over(
        level[None], level[:, None]
    )
    long = np.array(
        [
            np.ptp(cells[(between == between[one]) & alike[one]]) + 1
            >= STANDS_S / CELL_S
            for one in range(len(cells))
        ]
    )
    over = (
        np.array(
            [
                (stands_over(level[one], level[between == between[one]])).any()
                for one in range(len(cells))
            ]
        )
        & ~long
    )
    flat_ones = np.flatnonzero(~over)
    for one in flat_ones[~long[flat_ones]]:
        near = flat_ones[np.abs(cells[flat_ones] - cells[one]) <= BESIDE_S / CELL_S]
        lower = stands_over(level[one], level[near])
        lower &= np.r_[lower[1:], False] | np.r_[False, lower[:-1]]
        before, after = near[lower & (near < one)], near[lower & (near > one)]
        if len(before) or len(after):
            begins, ends = before[-1] if len(before) else -1, (
                after[0] if len(after) else len(cells)
            )
            beside = near[(near > begins) & (near < ends) & alike[one, near]]
            over[one] = (between[beside] == between[one]).all()
    return over[inside]


def agrees(
    level: np.ndarray, even: np.ndarray, centre: np.ndarray, known: np.ndarray
) -> np.ndarray:
    both = even & known
    near = ((np.abs(level - centre) <= AGREES_DB) & both).sum(-1)
    return (near >= OCTAVES) & (near >= both.sum(-1) - 1)


def cells_of(at: np.ndarray) -> np.ndarray:
    return np.floor(at / CELL_S).astype(int)


def places_apart(wave: np.ndarray, rate: int, at: np.ndarray) -> int:
    firsts: list[float] = []
    for one in np.sort(at):
        if not firsts or one >= firsts[-1] + APART_S:
            firsts.append(float(one))
    if len(firsts) > COPIES_AMONG:
        return len(firsts)
    size, mono = round(COPY_S * rate), np.pad(wave.mean(1), (0, round(COPY_S * rate)))
    hertz = np.fft.rfftfreq(2 * size, 1 / rate)
    band, apart = (hertz >= COPY_HZ[0]) & (hertz < COPY_HZ[1]), []
    for first in firsts:
        spectrum = (
            np.fft.rfft(mono[round(first * rate) :][:size] * np.hanning(size), 2 * size)
            * band
        )
        phase = spectrum / np.maximum(np.abs(spectrum), nf.TINY)
        if all(
            np.fft.irfft(phase * other.conj()).max() * size / band.sum() < COPY_LIKE
            for other in apart
        ):
            apart.append(phase)
    return len(apart)


def middle_of(
    level: np.ndarray, even: np.ndarray, at: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    _, inside, counts = np.unique(cells_of(at), return_inverse=True, return_counts=True)
    weights, centre, known = (
        1 / counts[inside],
        np.zeros(level.shape[1]),
        np.zeros(level.shape[1], bool),
    )
    for octave in range(level.shape[1]):
        here = np.flatnonzero(even[:, octave])
        known[octave] = weights[here].sum() >= 0.4 * weights.sum()
        if known[octave]:
            order = here[np.argsort(level[here, octave])]
            summed = np.cumsum(weights[order])
            centre[octave] = level[
                order[np.searchsorted(summed, summed[-1] / 2)], octave
            ]
    return centre, known


def states_of(
    at: np.ndarray, level: np.ndarray, even: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    left, found, cells = np.ones(len(at), bool), [], cells_of(at)
    while left.any() and len(found) < STATES:
        some = np.flatnonzero(left)
        tried = some[np.unique(np.linspace(0, len(some) - 1, TRIED).astype(int))]
        counts = [
            len(
                np.unique(
                    cells[some][agrees(level[some], even[some], level[one], even[one])]
                )
            )
            for one in tried
        ]
        best = tried[int(np.argmax(counts))]
        centre, known, same = level[best], even[best], some
        for _ in range(ROUNDS):
            same = some[agrees(level[some], even[some], centre, known)]
            if not len(same):
                break
            centre, known = middle_of(level[same], even[same], at[same])
        same = some[agrees(level[some], even[some], centre, known)]
        places = len(np.unique(cells[same]))
        if places < PLACES:
            break
        found.append((centre, known, places))
        left[same] = False
    return found


def apart_db(
    one: np.ndarray, known: np.ndarray, other: np.ndarray, others: np.ndarray
) -> float:
    both = known & others
    return float(np.median((one - other)[both])) if both.sum() >= 3 else 0.0


def filled(centre: np.ndarray, known: np.ndarray) -> np.ndarray:
    return np.interp(np.arange(len(centre)), np.flatnonzero(known), centre[known])


def rooms_among(
    states: list[tuple[np.ndarray, np.ndarray, int]], loud_db: float, rate: int
) -> list[Room]:
    rooms: list[Room] = []
    for centre, known, _ in sorted(states, key=lambda state: -state[2]):
        if (
            not no_room(filled(centre, known), loud_db, rate)
            and not humped(filled(centre, known))
            and all(
                abs(apart_db(centre, known, *room)) > OTHER_ROOM_DB for room in rooms
            )
        ):
            rooms.append((centre, known))
    return rooms


def silences(live: np.ndarray, step: float) -> list[tuple[int, int]]:
    return [run for run in nf.runs_of(~live) if (run[1] - run[0]) * step >= SILENCE_S]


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
    at, level, even = windows.at[kept], windows.level[kept], windows.even[kept]
    cells, score, said = cells_of(at), np.zeros((count, len(rooms))), []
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
    return score, said


def path_through(score: np.ndarray, silent: np.ndarray) -> np.ndarray:
    count, rooms = score.shape
    total, came = score[0].copy(), np.zeros((count, rooms), int)
    for second in range(1, count):
        moves = MOVES_AT_SILENCE if silent[second] else MOVES
        best = int(total.argmax())
        stays = total >= total[best] - moves
        came[second] = np.where(stays, np.arange(rooms), best)
        total = np.where(stays, total, total[best] - moves) + score[second]
    path = np.zeros(count, int)
    path[-1] = int(total.argmax())
    for second in range(count - 1, 0, -1):
        path[second - 1] = came[second, path[second]]
    return path


def clips_of(
    quiet: list[tuple[int, int]], step: float, count: int
) -> list[tuple[int, int]]:
    borders = np.unique(
        np.r_[
            0, [round((first + last) / 2 * step) for first, last in quiet], count
        ].astype(int)
    )
    return [(int(first), int(last)) for first, last in itertools.pairwise(borders)]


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
    return (first + inside) * windows.step, (level + chance - room)[:, good]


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
        elif (
            sides
            and not windows.sung[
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


def spectrum_of(wave: np.ndarray, rate: int, at: np.ndarray, step: float) -> np.ndarray:
    marks = np.zeros(len(wave), bool)
    for time in at:
        first = round(time * rate)
        marks[first : first + (FRAMES - 1) * HOP + SIZE] = True
    rows: dict[int, list[np.ndarray]] = {LONG: [], LONG // 4: []}
    for first, last in nf.runs_of(marks):
        for size, values in rows.items():
            if last - first >= size:
                values.append(powers(wave[first:last], size, size // 4))
    if sum(map(len, rows[LONG])) >= LONG_LEAST:
        return np.concatenate(rows[LONG]).mean(0)
    mean, hertz = (
        np.concatenate(rows[LONG // 4]).mean(0),
        np.arange(nf.BINS) * rate / nf.SIZE,
    )
    coarse = np.arange(len(mean)) * rate / (LONG // 4)
    summed, half = np.r_[0, np.cumsum(mean)], np.maximum(
        coarse * (2 ** (SHORT_OCTAVE / 2) - 1), coarse[1]
    )
    first = np.clip(np.floor((coarse - half) / coarse[1]).astype(int), 1, len(mean) - 1)
    last = np.clip(
        np.ceil((coarse + half) / coarse[1]).astype(int) + 1, first + 1, len(mean)
    )
    return np.exp(
        np.interp(
            hertz,
            coarse,
            np.log(
                np.maximum((summed[last] - summed[first]) / (last - first), nf.TINY)
            ),
        )
    )


def bins_of(octaves: np.ndarray, rate: int) -> np.ndarray:
    hertz = np.arange(nf.BINS) * rate / nf.SIZE
    place = np.clip(
        np.floor(np.log2(np.maximum(hertz, 1) / EDGES_HZ[0])).astype(int),
        0,
        len(octaves) - 1,
    )
    return octaves[place]


def row_of(
    wave: np.ndarray, rate: int, windows: Windows, here: np.ndarray, good: np.ndarray
) -> np.ndarray:
    level, mean = windows.level[here], db(np.mean(10 ** (windows.level[here] / 10), 0))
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


def lows_under_singing(
    wave: np.ndarray, rate: int, closed: np.ndarray | None, count: int
) -> np.ndarray:
    hertz, step = np.arange(nf.BINS) * rate / nf.SIZE, nf.HOP / rate
    lows, voice = hertz < LOWS_TO_HZ, (hertz > LOWEST_VOICE_HZ) & (hertz < VOICE_TO_HZ)
    power = powers(wave, nf.SIZE, nf.HOP)
    top = power[:, voice].max(1)
    first = np.argmax(
        (power > top[:, None] * 10 ** (-PARTIAL_DB / 10)) & (hertz > LOWEST_VOICE_HZ), 1
    )
    sung = top > np.percentile(top, 95) * 10 ** (-SUNG_DB / 10)
    if closed is not None:
        sung &= views(closed, nf.SIZE)[:: nf.HOP][: len(sung)].max(1) < OPEN
    free, power = np.arange(lows.sum()) < first[:, None] - BESIDE_BINS, db(
        power[:, lows]
    )
    told, about = np.full((count, int(lows.sum())), np.nan), -10 * np.log10(
        -np.log(1 - np.array(LOWS_AT))
    )
    for second in range(count):
        here = np.flatnonzero(
            sung[
                max(0, round((second - LOWS_S) / step)) : round(
                    (second + 1 + LOWS_S) / step
                )
            ]
        ) + max(0, round((second - LOWS_S) / step))
        if len(here) < LOWS_LEAST:
            continue
        there = np.ma.masked_array(power[here], ~free[here])
        enough = free[here].sum(0) >= max(LOWS_LEAST, LOWS_SHARE * len(here))
        for one in np.flatnonzero(enough):
            low, middle, high = np.quantile(there[:, one].compressed(), LOWS_AT) + about
            told[second, one] = middle if high - low <= LOWS_STEADY_DB else np.nan
    return told


def with_the_lows(
    floors: np.ndarray, lows: np.ndarray
) -> tuple[np.ndarray, list[float | None]]:
    made, wide = floors.copy(), np.pad(lows, ((0, 0), (1, 1)), constant_values=np.nan)
    smooth = np.ma.masked_invalid(
        np.stack([wide[:, :-2], wide[:, 1:-1], wide[:, 2:]])
    ).mean(0)
    smooth.mask = np.isnan(lows)
    made[:, : lows.shape[1]] = np.maximum(
        made[:, : lows.shape[1]], 10 ** (smooth.filled(-200.0) / 10)
    )
    return made, [
        None if np.isnan(row).all() else round(float(np.nanmedian(row)), 1)
        for row in lows[:, 3:15:2].T
    ]


def lowest_of(level: np.ndarray, good: np.ndarray) -> tuple[float, float]:
    some = np.sort(level[good])[:OCTAVES]
    return float(some.mean()), float(np.ptp(some))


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
            and spread <= ALIKE_DB
            and by >= DOWN_DB
        ):
            return by, places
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
    lowest, apart = over.min(1) + CHANCE_OF_AN_OCTAVE_DB, np.ptp(over, axis=1)
    near, far = min(AT_AN_END_DB[0], down_db / 6), min(AT_AN_END_DB[1], down_db / 2)
    opened = np.interp(
        lowest,
        (near, far, down_db - far, down_db - near),
        (0, far, down_db - far, down_db),
    )
    alone = np.interp(apart, ROOM_ALONE_DB, (1, 0)) * np.minimum(opened / far, 1)
    opened = np.minimum(opened + alone * apart, down_db)
    for first, last in nf.runs_of(opened > 0):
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
    level = level_of(floors, windows)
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


def second_of(at: np.ndarray, count: int) -> np.ndarray:
    return np.minimum(at.astype(int), count - 1)


def to_the_lower(
    windows: Windows,
    kept: np.ndarray,
    rooms: list[Room],
    quiet: list[tuple[int, int]],
    path: np.ndarray,
    near: np.ndarray,
) -> np.ndarray:
    heard, borders = (
        windows.at[
            kept[
                near[path[second_of(windows.at[kept], len(path))], np.arange(len(kept))]
            ]
        ],
        np.flatnonzero(np.diff(path)) + 1,
    )
    moved = path.copy()
    for border, begins, ends in zip(
        borders, np.r_[0, borders], np.r_[borders[1:], len(path)], strict=False
    ):
        left, right = (
            heard[(heard >= begins) & (heard < border)],
            heard[(heard >= border) & (heard < ends)],
        )
        if (
            not len(left)
            or not len(right)
            or any(left[-1] < first * windows.step < right[0] for first, _ in quiet)
            or min(len(np.unique(np.floor(side / APART_S))) for side in (left, right))
            >= PLACES
        ):
            continue
        first, last = int(left[-1]) + 1, int(right[0])
        some, other = path[border - 1], path[border]
        moved[first:last] = some if apart_db(*rooms[some], *rooms[other]) < 0 else other
    return moved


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
    return path, np.stack(near)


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
    octaves, most = np.arange(len(room[1])), level_of(row[None], windows)[0]
    for one in range(len(floors)):
        beside, away = here[near == one], float(
            np.median((room[0] - level[one])[room[1]])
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
            and not (-np.inf if only_tails else CHANGES_DB[0]) <= away <= CHANGES_DB[1]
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
                np.where(bins, row, moved) if told[one] else row
            ), True
    return made, raised


def lasting(at: np.ndarray, marks: np.ndarray, step: float) -> np.ndarray:
    frames = np.round(at / step).astype(int)
    line = np.zeros(frames[-1] + 1, bool)
    line[frames[marks]] = True
    for first, last in nf.runs_of(line):
        if last - first < FRAMES - TOUCH_FRAMES:
            line[first:last] = False
    return line[frames]


def between(
    second: np.ndarray, room_at: np.ndarray, lower_at: np.ndarray, reaches: np.ndarray
) -> np.ndarray:
    lower, inside = np.unique(lower_at.astype(int), return_inverse=True)
    lowest = np.ones(len(lower))
    np.minimum.at(lowest, inside, reaches)
    room = np.setdiff1d(room_at.astype(int), lower)
    order = np.argsort(at := np.r_[room, lower])
    return (
        np.interp(second, at[order], np.r_[np.ones(len(room)), lowest][order])
        if len(at)
        else np.ones(len(second))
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
    tails, inside = tails_of(windows, silences_beside(windows, *room)), [
        (max(first, begins), min(last, ends))
        for begins, ends in clips
        if min(last, ends) > max(first, begins)
    ]
    says = [
        (
            None
            if (over := lowest_over(windows, clip, tails, *room)) is None
            else bool(np.median(over) < -under)
        )
        for clip in inside
    ]
    mostly, shares = says.count(True) > says.count(False), []
    for (begins, ends), lower in zip(inside, says, strict=False):
        share = np.full(
            ends - begins, 0.0 if (mostly if lower is None else lower) else 1.0
        )
        if lower and raised_by_db is not None and raised_by_db <= A_BIT_LOUDER_DB:
            at, over = moments_of(windows, (begins, ends), tails, *room)
            middle = np.median(over, 1)
            goes_under = lasting(at, middle < -under, windows.step)
            share = between(
                np.arange(begins, ends),
                heard_at[(heard_at >= begins) & (heard_at < ends)],
                at[goes_under],
                np.clip(1 + middle[goes_under] / max(raised_by_db, nf.TINY), 0, 1),
            )
            share[over_db[begins - first : ends - first] > A_BIT_LOUDER_DB] = 0
        shares.append(share)
    return np.concatenate(shares)


def nearest_told(told: np.ndarray, clips: list[tuple[int, int]]) -> np.ndarray:
    nearest = np.full(len(told), -1)
    for first, last in clips:
        at = first + np.flatnonzero(told[first:last])
        if len(at):
            nearest[first:last] = at[
                np.abs(np.arange(first, last)[:, None] - at).argmin(1)
            ]
    return nearest


def gliding(
    share: np.ndarray,
    low_db: np.ndarray,
    high_db: np.ndarray,
    louder: np.ndarray,
    counts: np.ndarray,
    clips: list[tuple[int, int]],
) -> np.ndarray:
    made, climb = share.copy(), high_db - low_db
    for first, last in clips:
        for one, beside in [(one, one - 1) for one in range(first + 1, last)] + [
            (one, one + 1) for one in range(last - 2, first - 1, -1)
        ]:
            if louder[one] and counts[beside]:
                level = low_db[beside] + made[beside] * climb[beside]
                made[one] = np.clip(
                    (level - low_db[one]) / climb[one] + 1 / GLIDE_S, 0, made[one]
                )
    return made


def moved_by(octaves: np.ndarray, rate: int) -> np.ndarray:
    hertz, middles = np.arange(nf.BINS) * rate / nf.SIZE, np.sqrt(
        EDGES_HZ[1:] * EDGES_HZ[:-1]
    )
    return 10 ** (
        np.interp(np.log(np.maximum(hertz, 1)), np.log(middles), octaves) / 10
    )


def as_the_nearest_rests(
    floors: np.ndarray,
    windows: Windows,
    own: np.ndarray,
    path: np.ndarray,
    share: np.ndarray,
) -> np.ndarray:
    made, level, second = (
        floors.copy(),
        level_of(floors, windows),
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


def told_of(room: Room, first: int, last: int, places: int, level: np.ndarray) -> dict:
    over = (
        float(np.median((room[0] - np.median(level, 0))[room[1]]))
        if len(level)
        else None
    )
    told = {
        "from": int(first),
        "to": int(last),
        "places": places,
        "bands_db": [
            round(float(one), 1) if yes else None
            for one, yes in zip(*room, strict=False)
        ],
        "over_the_floor_db": None if over is None else round(over, 1),
    }
    return told if places >= PLACES else {**told, "says": "too few places"}


def floors_of_rooms(
    wave: np.ndarray,
    windows: Windows,
    kept: np.ndarray,
    rooms: list[Room],
    floors: np.ndarray,
    told: np.ndarray,
    known: np.ndarray,
    only_bare: bool,
) -> Heard:
    count, rate, level, quiet = (
        len(floors),
        windows.rate,
        level_of(floors, windows),
        silences(windows.live, windows.step),
    )
    path, near = ways_of(windows, kept, rooms, quiet, count)
    if only_bare:
        path = to_the_lower(windows, kept, rooms, quiet, path, near)
    own = kept[near[path[second_of(windows.at[kept], count)], np.arange(len(kept))]]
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
    share, nearest = np.zeros(count), np.full(count, -1.0)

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
        inside, held = inside[holds], held[holds]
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
    low = round(LOW_HZ * nf.SIZE / rate)
    for first, last in clips:
        here, inside = within(first, last), np.arange(first, last)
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
        near, middle = nearest_told(told, clips), lambda rows: np.median(
            level_of(rows, windows), 1
        )
        before = np.where(
            (raised & (near >= 0))[:, None], floors[np.maximum(near, 0)], floors
        )
        low_db, high_db = middle(before), middle(opened)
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
            np.maximum(before, nf.TINY) ** (1 - share)
            * np.maximum(opened, nf.TINY) ** share
        )[raised]
        nearest[raised & (share[:, 0] < 1)] = 0
    made = as_the_nearest_rests(made, windows, own, path, nearest)
    return Heard(
        made,
        (told | raised) & heard,
        None,
        {"parts": parts, "changed": True, "lows_db": lows},
    )


def stretches_of(windows: Windows, some: np.ndarray) -> list[list[float]]:
    borders = np.flatnonzero(np.diff(windows.at[some]) > APART_S) + 1
    length = ((FRAMES - 1) * HOP + SIZE) / windows.rate
    return [
        [
            round(float(windows.at[one[0]]), 2),
            round(float(windows.at[one[-1]]) + length, 2),
        ]
        for one in np.split(some, borders)
        if len(one)
    ]


def agreed_by_rests(
    windows: Windows, kept: np.ndarray, level: np.ndarray
) -> np.ndarray:
    if not len(kept):
        return np.zeros(len(level), bool)
    cells, _, rests, between = rests_of(windows, kept)
    near = (
        np.abs((cells + 0.5) * CELL_S - np.arange(len(level))[:, None] - 0.5)
        <= BESIDE_S
    )
    near &= np.median(np.abs(rests - level[:, None])[..., 1:], -1) <= SAME_LEVEL_DB
    return np.array([len(np.unique(between[one])) >= SAME_LEAST for one in near])


def finely_read(wave: np.ndarray, windows: Windows, kept: np.ndarray) -> np.ndarray:
    size = (FRAMES - 1) * HOP + SIZE
    shape, first = np.hanning(size + 1)[:-1].astype(np.float32), np.round(
        windows.at[kept] * windows.rate
    ).astype(int)
    power = sum(
        np.abs(np.fft.rfft(views(channel, size)[first] * shape, nf.SIZE, axis=1)) ** 2
        for channel in wave.T
    )
    return db(
        in_octaves(
            power / wave.shape[1] * 2 / (nf.SIZE * np.square(shape).sum()),
            windows.rate,
            FINE_EDGES_HZ,
        )
    )


def stands_higher(
    rests: np.ndarray, between: np.ndarray, floor: float, before: float
) -> bool:
    agree = np.abs(rests - floor) <= SAME_LEVEL_DB
    return len(np.unique(between[agree])) >= SAME_LEAST and bool(
        np.median(rests) > (floor + before) / 2
    )


def octaves_nearer(
    wave: np.ndarray, windows: Windows, kept: np.ndarray, by_bare: Heard, by_all: Heard
) -> np.ndarray:
    size, count = (FRAMES - 1) * HOP + SIZE, len(by_bare.floors)
    fine, fine_before = (
        db(in_octaves(seen_through(some.floors, size), windows.rate, FINE_EDGES_HZ))
        for some in (by_bare, by_all)
    )
    nearer = np.zeros(fine.shape, bool)
    if not len(kept):
        return nearer
    cells, inside, rests, between = rests_of(windows, kept)
    read, second = finely_read(wave, windows, kept), np.minimum(
        ((cells + 0.5) * CELL_S).astype(int), count - 1
    )
    read = np.stack([np.median(read[inside == one], 0) for one in range(len(cells))])
    level, before = (
        level_of(some.floors, windows)[second] for some in (by_bare, by_all)
    )
    rest, known = (
        ~stands_over(rests, np.maximum(level, before)),
        by_bare.known & by_all.known,
    )
    apart = known[:, None] & (np.abs(fine - fine_before) >= HIGHER_DB)
    for part in by_bare.told.get("parts") or [{"from": 0, "to": count}]:
        here = rest & (second >= part["from"]) & (second < part["to"])
        for octave in range(fine.shape[1]):
            some, there = here & apart[second, octave], part["from"] + np.flatnonzero(
                apart[part["from"] : part["to"], octave]
            )
            if some.sum() >= SAME_LEAST:
                to_bare, to_all = (
                    abs(np.median(read[some, octave] - one[second[some], octave]))
                    for one in (fine, fine_before)
                )
            elif len(there) and here.sum() >= SAME_LEAST:
                to_bare, to_all = (
                    abs(np.median(read[here, octave]) - np.median(one[there, octave]))
                    for one in (fine, fine_before)
                )
            else:
                continue
            nearer[part["from"] : part["to"], octave] = to_bare <= to_all - CLEARLY_DB
    near = rest & (
        np.abs((cells + 0.5) * CELL_S - np.arange(count)[:, None] - 0.5) <= BESIDE_S
    )
    for octave in range(fine.shape[1]):
        for first, last in nf.runs_of(
            nearer[:, octave] & (fine[:, octave] - fine_before[:, octave] >= HIGHER_DB)
        ):
            nearer[first:last, octave] = all(
                stands_higher(
                    read[near[one], octave],
                    between[near[one]],
                    fine[one, octave],
                    fine_before[one, octave],
                )
                for one in range(first, last)
            )
    return nearer


def lower_unless_agreed(
    wave: np.ndarray, windows: Windows, bare: np.ndarray, by_bare: Heard, by_all: Heard
) -> Heard:
    level, before = (level_of(one.floors, windows) for one in (by_bare, by_all))
    over = (level - before)[:, 1:] >= HIGHER_DB
    over = (over[:, :-1] & over[:, 1:]).any(1)
    agreed, nearer = agreed_by_rests(windows, bare, level), octaves_nearer(
        wave, windows, bare, by_bare, by_all
    )
    more, lost, not_agreed = (
        by_bare.known & ~by_all.known,
        by_all.known & ~by_bare.known,
        np.zeros(len(level), bool),
    )
    for first, last in [
        *nf.runs_of(over & by_bare.known & by_all.known),
        *nf.runs_of(more),
    ]:
        not_agreed[first:last] = not agreed[first:last].all()
    made = np.where(
        not_agreed[:, None], np.minimum(by_bare.floors, by_all.floors), by_bare.floors
    )
    made[lost | not_agreed & more] = by_all.floors[lost | not_agreed & more]
    place = np.clip(
        np.searchsorted(
            FINE_EDGES_HZ, np.arange(nf.BINS) * windows.rate / nf.SIZE, side="right"
        )
        - 1,
        0,
        nearer.shape[1] - 1,
    )
    made = np.where(nearer[:, place] | ~by_all.known[:, None], made, by_all.floors)
    changed = [
        [int(first), int(last), *FINE_EDGES_HZ[octave : octave + 2].tolist()]
        for octave in range(nearer.shape[1])
        for first, last in nf.runs_of(nearer[:, octave])
    ]
    told = {
        "changed_s": changed,
        **{
            name: [[int(first), int(last)] for first, last in nf.runs_of(some)]
            for name, some in (("not_agreed_s", not_agreed), ("floor_doubtful_s", lost))
        },
    }
    return Heard(
        made, by_all.known | by_bare.known & ~not_agreed, None, {**by_bare.told, **told}
    )


def rooms_heard(
    wave: np.ndarray, rate: int, floors: np.ndarray, known: np.ndarray
) -> Heard | None:
    wave = np.asarray(wave, np.float32)
    wave = wave[:, None] if wave.ndim == 1 else wave
    windows = even_windows(wave, rate)
    if windows is None:
        return None
    floors, known = np.array(floors, np.float32), np.array(known, bool)
    if gate := gate_heard(wave, rate, windows, floors, known):
        return gate
    told = known & ~no_room(db(in_octaves(floors, rate)), windows.loud_db, rate)
    kept = np.flatnonzero(
        windows.still & ~no_room(windows.level, windows.loud_db, rate)
    )
    over = over_the_rests_beside(windows, kept) if len(kept) else np.zeros(0, bool)

    def by_rests(windows: Windows, some: np.ndarray, only_bare: bool) -> Heard:
        rooms = (
            rooms_among(
                states_of(windows.at[some], windows.level[some], windows.even[some]),
                windows.loud_db,
                rate,
            )
            if len(some)
            else []
        )
        return (
            floors_of_rooms(wave, windows, some, rooms, floors, told, known, only_bare)
            if rooms
            else Heard(floors, told, None, {"parts": [], "lows_db": None})
        )

    heard = by_rests(windows, kept[~over], True)
    if len(kept):
        heard = lower_unless_agreed(
            wave,
            windows,
            kept[~over],
            heard,
            by_rests(replace(windows, evenly=False), kept, False),
        )
    return Heard(
        heard.floors,
        heard.known,
        None,
        {
            **heard.told,
            "no_rests_s": stretches_of(windows, kept[over]),
            "changed": bool(
                (heard.known != known).any() or (heard.floors != floors).any()
            ),
        },
    )
