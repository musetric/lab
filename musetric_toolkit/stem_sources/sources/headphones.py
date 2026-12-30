# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import minimum_filter, uniform_filter1d
from scipy.signal import fftconvolve

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.locations import STEM_PROJECT
from musetric_toolkit.stem_sources.sources import delays, leaks

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import ThreadPoolExecutor

HERE = STEM_PROJECT / "tools" / "sources"
OVER, FLOOR_DB, OWN_FLOOR, MOST_FRAMES = (4.0, -26.0, 0.3, 3000)
FROM_EDGE_S, LEAST_FRAMES = (0.05, 60)
FRAME_S = lf.HOP / lf.RATE
BAND = "song"
LEAST_LATE_S = 0.00025
HARMLESS_DB = -45.0
CLIMB, TAPS, PASSES, ROUNDS = ((3, 6, 10), 6, 2, 2)
WIDTHS_S, BESIDE, STEADY = (
    (51.2, 25.6, 12.8, 6.4, 3.2, 1.6, 0.8, 0.4, 0.2, 0.1),
    4,
    10.0,
)
STEADIES = (10.0, 100.0, 1000.0)
WHOLE, TONES_HZ = ((0,), (0, 150, 400, 1000, 2500, 8000))
HEAD, LOUDNESS = ("head", "loudness")
ROUNDS_OF_LEVEL = (
    HEAD,
    HEAD,
    WHOLE,
    HEAD,
    LOUDNESS,
    WHOLE,
    WHOLE,
    HEAD,
    TONES_HZ,
    TONES_HZ,
    TONES_HZ,
)
LEVEL_LOOKS = 3
TOGETHER, TURNS_S, HEAD_HZ, FASTEST, OVERLAP = (
    4,
    np.arange(-64, 65) * 1.25e-05,
    8000,
    6,
    2.0,
)
STILLNESS, HEAD_BINS, HEAD_LEAST, HEAD_JUMPS = ((0.3, 3.0, 30.0), 8, 10.0, 20.0)
GROUPS, LOUD_FROM_DB, GROUP_LEAST, BY_CHANCE = (range(3), -15.0, 100.0, 8.0)
REST_FRAMES, REST_LOOKS, HIGHER_DB, SEAM_S = (22, 10, 0.1, 0.02)
CLOSED, NEVER_NEARER = (10 ** (-2.5), 0.01)
LOUDEST_IN_A_SOURCE, GAIN_BINS = (1.0, 9)
SHORT, SHORTS, LOUDER_DB = (256, 8, (2.0, 4.0))
LOUDNESS_DB = np.arange(-78, 13, 3.0)


@dataclass(frozen=True)
class Take:
    among: np.ndarray
    loudness: lf.Loudness


def paused(voice: lf.Voice, pauses: list[tuple[float, float]]) -> lf.Voice:
    at, quiet = (np.arange(voice.count) * FRAME_S, np.zeros(voice.count, bool))
    for start, stop in pauses:
        quiet |= (at >= start + FROM_EDGE_S) & (at <= stop - FROM_EDGE_S)
    return replace(voice, sings=~quiet)


def learned(
    voice: lf.Voice, rest: np.ndarray, known: lf.Known, among: np.ndarray
) -> Take | None:
    inside = replace(voice, alive=voice.quiet & among)
    return (
        Take(among, lf.loudness_fit(inside, rest, known))
        if inside.alive.sum() >= LEAST_FRAMES
        else None
    )


def shares_by_bin(loudness: lf.Loudness) -> np.ndarray:
    kept = (
        np.where(np.convolve(loudness.sure > lf.SURE, np.ones(3), "same") >= 2, 1, 0)[
            :, None
        ]
        * loudness.shares
    )
    return np.stack(
        [np.interp(np.arange(lf.BINS), lf.NARROW_MIDDLE, share) for share in kept.T]
    ).astype(np.float32)


def explained(known: lf.Known, take: Take, begin: int, end: int) -> np.ndarray:
    leak = np.zeros((end - begin, lf.BINS), np.float32)
    for wave, share in zip(known.waves, shares_by_bin(take.loudness), strict=False):
        if share.any():
            leak += lf.loudness_of(wave, begin, end) * share
    return leak * take.among[begin:end, None]


def stays(
    voice: lf.Voice,
    rest: np.ndarray,
    leak: np.ndarray,
    begin: int,
    end: int,
    own_floor: np.ndarray | float = 0.0,
    over: float = OVER,
    floor_db: float = FLOOR_DB,
) -> np.ndarray:
    level = lf.smoothed(np.abs(lf.spectra(rest, begin, end)) ** 2, 3, 3)
    share = np.minimum(over * leak / np.maximum(level, 1e-20), 1) ** 2
    least = np.maximum(
        10 ** (floor_db / 10), np.minimum(own_floor / np.maximum(level, 1e-20), 1)
    )
    gain = np.sqrt(np.maximum(1 - share, least))
    return np.where(voice.alive[begin:end, None], gain, 1).astype(np.float32)


def own_floor_of(voice: lf.Voice, rest: np.ndarray) -> np.ndarray:
    kept, every = ([], max(1, int((voice.quiet & voice.alive).sum()) // MOST_FRAMES))
    for begin, end in lf.stretches(voice.count):
        still = np.flatnonzero((voice.quiet & voice.alive)[begin:end])[::every]
        if len(still):
            kept.append(
                lf.smoothed(np.abs(lf.spectra(rest, begin, end)) ** 2, 3, 3)[still]
            )
    return (
        np.quantile(np.concatenate(kept), OWN_FLOOR, axis=0).astype(np.float32)
        if kept
        else np.zeros(lf.BINS, np.float32)
    )


def beside_the_filter(
    voice: lf.Voice,
    rest: np.ndarray,
    known: lf.Known,
    takes: list[Take],
    over: float = OVER,
    floor_db: float = FLOOR_DB,
) -> np.ndarray:
    sound, own_floor = (lf.Sound(len(rest)), own_floor_of(voice, rest))
    for begin, end in lf.stretches(voice.count):
        leak = sum(
            (explained(known, take, begin, end) for take in takes),
            np.zeros((end - begin, lf.BINS), np.float32),
        )
        sound.add(
            lf.spectra(rest, begin, end)
            * (1 - stays(voice, rest, leak, begin, end, own_floor, over, floor_db)),
            begin,
        )
    return sound.whole(len(rest))


def comes_after(found: delays.Delays) -> bool:
    lates, lasts = (
        np.array([late for _, _, late in found.takes]),
        np.array([end - begin for begin, end, _ in found.takes]),
    )
    return bool(lasts[lates >= LEAST_LATE_S].sum() > lasts.sum() / 2)


def sources_of(
    voice: lf.Voice, waves: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict]:
    kept, told = ({}, {})
    for name, wave in waves.items():
        found = delays.delays_of(voice, wave)
        behind = name == BAND or comes_after(found)
        told[name] = {"heard": found.heard and behind, "said": round(found.said, 1)}
        if found.heard and (not behind):
            told[name]["not_after_the_source_ms"] = round(1000 * found.takes[0][2], 2)
        if told[name]["heard"]:
            told[name] |= {
                "takes": [
                    [round(begin, 1), round(end, 1), round(1000 * late, 3)]
                    for begin, end, late in found.takes
                ],
                "unsure": [
                    [round(begin, 2), round(end, 2)] for begin, end in found.unsure
                ],
            }
            kept[name] = delays.as_heard(wave, found.takes, len(voice.wave))
    return (kept, told)


def nothing_in(length: int, told: dict) -> tuple[np.ndarray, list[list[float]]]:
    share, spans = (
        np.ones(length, np.float32),
        sorted(span for row in told.values() for span in row.get("unsure", ())),
    )
    at = np.arange(length) / lf.RATE
    for begin, end in spans:
        near = slice(
            max(0, round((begin - SEAM_S) * lf.RATE)),
            max(0, round((end + SEAM_S) * lf.RATE)),
        )
        share[near] = np.minimum(
            share[near],
            np.clip(np.maximum(begin - at[near], at[near] - end) / SEAM_S, 0, 1),
        )
    return (share, spans)


def known_of(sources: dict[str, np.ndarray], taps: int) -> lf.Known:
    return lf.Known(
        tuple(sources),
        tuple(sources.values()),
        taps,
        voices=tuple(name for name in sources if name != BAND),
    )


def long_filter(
    voice: lf.Voice, sources: dict[str, np.ndarray], taps: int, pool: ThreadPoolExecutor
) -> lf.Filter:
    found = None
    for length in [*(short for short in CLIMB if short < taps), taps]:
        for _ in range(PASSES):
            found = lf.one_filter(voice, known_of(sources, length), found, pool)
    return found


def learned_in_pauses(
    quiet: lf.Voice, known: lf.Known, before: lf.Filter | None, pool: ThreadPoolExecutor
) -> lf.Filter:
    _, still = lf.sums_of(
        quiet, known, before, np.arange(quiet.count) // lf.CHUNK % lf.FOLDS, pool
    )
    gram, cross = (still.gram.astype(np.complex128), still.cross.astype(np.complex128))
    held = lf.held_out(
        *still.gained(lf.fitted(gram.sum(0) - gram, cross.sum(0) - cross)), still.power
    )
    return lf.Filter(known, lf.fitted(gram.sum(0), cross.sum(0)), held, held, "paused")


def pause_filter(
    quiet: lf.Voice, sources: dict[str, np.ndarray], taps: int, pool: ThreadPoolExecutor
) -> lf.Filter:
    found = None
    for length in [*(short for short in CLIMB if short < taps), taps]:
        for _ in range(PASSES):
            found = learned_in_pauses(quiet, known_of(sources, length), found, pool)
    return found


@dataclass(frozen=True)
class Level:
    along: np.ndarray
    apart: np.ndarray
    told: list[float] | str | None

    def gain(self, along: np.ndarray, size: np.ndarray) -> np.ndarray:
        return 2 * (along * self.apart.conj()).real - size * np.abs(self.apart) ** 2


def steady(count: int) -> Level:
    return Level(np.ones(count, complex), np.ones(count, complex), None)


def level_along(along: np.ndarray, size: np.ndarray) -> Level:
    best, summed = (steady(len(along)), [])
    most = float(best.gain(along, size).sum()) + BY_CHANCE
    for width in WIDTHS_S:
        at = (
            np.arange(
                -round(3 * width / FRAME_S) - BESIDE,
                round(3 * width / FRAME_S) + BESIDE + 1,
            )
            * FRAME_S
        )
        near = np.exp(-0.5 * (at / width) ** 2)
        apart = np.where(np.abs(at) < (BESIDE - 0.5) * FRAME_S, 0, near)
        summed.append(
            (
                width,
                [
                    [
                        fftconvolve(values, weights)[len(at) // 2 :][: len(along)]
                        for values in (along, size)
                    ]
                    for weights in (near, apart)
                ],
            )
        )
    for lean in STEADIES:
        wider = wider_apart = np.ones(len(along), complex)
        for width, ((ours, theirs), (ours_apart, theirs_apart)) in summed:
            wider, wider_apart = (
                (ours + lean * wider) / (np.maximum(theirs, 0) + lean),
                (ours_apart + lean * wider_apart)
                / (np.maximum(theirs_apart, 0) + lean),
            )
            tried = Level(wider, wider_apart, [width, lean])
            gain = float(tried.gain(along, size).sum())
            if gain > most:
                best, most = (tried, gain)
    return best


def level_by_loudness(
    along: np.ndarray, size: np.ndarray, loudness_db: np.ndarray
) -> Level:
    folds = np.arange(len(along)) // lf.CHUNK % lf.FOLDS
    at = np.clip(np.searchsorted(LOUDNESS_DB, loudness_db), 0, len(LOUDNESS_DB) - 1)

    def near(values, among):
        return np.convolve(
            np.bincount(at[among], values[among], len(LOUDNESS_DB)),
            (0.25, 0.5, 0.25),
            "same",
        )

    def curve(among):
        return (
            near(along.real, among)
            + STEADY * along.real[among].sum() / max(size[among].sum(), 1e-09)
        ) / (near(size, among) + STEADY)

    apart = np.zeros(len(along), complex)
    for fold in range(lf.FOLDS):
        apart[folds == fold] = curve(folds != fold)[at[folds == fold]]
    return Level(
        np.interp(
            loudness_db, LOUDNESS_DB - 1.5, curve(np.ones(len(along), bool))
        ).astype(complex),
        apart,
        "by loudness",
    )


def groups_of(voice: lf.Voice) -> tuple[np.ndarray, np.ndarray]:
    loudness_db = 10 * np.log10(np.maximum(voice.level / max(voice.loud, 1e-20), 1e-12))
    count, inside = (voice.count, lf.SIZE // SHORT)
    blocks = (
        lf.moved(
            voice.wave, lf.SIZE - lf.HOP, (count * (lf.HOP // SHORT) + inside) * SHORT
        )
        .reshape(-1, SHORT)
        .astype(np.float64)
    )
    softest = sliding_window_view(uniform_filter1d((blocks**2).mean(1), 2), inside)[
        :: lf.HOP // SHORT
    ][:count].min(1)
    softest_db = 10 * np.log10(np.maximum(softest / max(voice.loud, 1e-20), 1e-12))
    return (
        np.where(voice.quiet, 0, np.where(softest_db > LOUD_FROM_DB, 2, 1)),
        loudness_db,
    )


def best_in_each(
    groups: np.ndarray,
    levels: list[Level],
    along: np.ndarray,
    size: np.ndarray,
    own: Callable[[np.ndarray, np.ndarray], Level] | None,
) -> tuple[Level, list | None]:
    made, told = (steady(len(along)), [])
    for group in GROUPS:
        inside = groups == group
        tried = [
            steady(len(along)),
            *levels,
            *([own(along * inside, size * inside)] if own else []),
        ]
        gains = [
            float(level.gain(along, size)[inside].sum()) - BY_CHANCE * (at > 0)
            for at, level in enumerate(tried)
        ]
        best = tried[int(np.argmax(gains))]
        made.along[inside], made.apart[inside] = (
            best.along[inside],
            best.apart[inside],
        )
        told.append(best.told)
    return (made, told if any(told) else None)


def way_of_the_head(score: np.ndarray, stillness: float) -> np.ndarray:
    moves, middle = (
        stillness * np.arange(-FASTEST, FASTEST + 1) ** 2,
        score.shape[1] // 2,
    )
    best, came = (score[0] - 0.001 * np.abs(np.arange(score.shape[1]) - middle), [])
    for row in score[1:]:
        before = (
            sliding_window_view(
                np.pad(best, FASTEST, constant_values=-np.inf), 2 * FASTEST + 1
            )
            - moves
        )
        top = before.argmax(1)
        kept, high = (before[np.arange(len(top)), top], int(best.argmax()))
        jumps = kept < best[high] - HEAD_JUMPS
        came.append(np.where(jumps, high - np.arange(len(top)), top - FASTEST))
        best = np.where(jumps, best[high] - HEAD_JUMPS, kept) + row
    path = [int(best.argmax())]
    for back in reversed(came):
        path.append(path[-1] + int(back[path[-1]]))
    return np.array(path[::-1])


def head_along(cross: np.ndarray) -> tuple[np.ndarray, float | None]:
    halves = np.arange(cross.shape[1]) // HEAD_BINS % 2
    scores = [
        2
        * (
            cross[:, halves == half]
            @ np.exp(
                2j * np.pi * lf.HERTZ[: cross.shape[1]][halves == half, None] * TURNS_S
            )
        ).real
        / OVERLAP
        for half in (0, 1)
    ]
    rows, middle = (np.arange(len(cross)), len(TURNS_S) // 2)
    best, most = (
        None,
        HEAD_LEAST + float(sum(score[:, middle].sum() for score in scores)),
    )
    for stillness in STILLNESS:
        gain = float(
            sum(
                (
                    there[rows, way_of_the_head(here, stillness)].sum()
                    for here, there in (scores, scores[::-1])
                )
            )
        )
        if gain > most:
            best, most = (stillness, gain)
    path = (
        np.full(len(cross), middle)
        if best is None
        else way_of_the_head(sum(scores), best)
    )
    return (TURNS_S[path], best)


def sung_parts(
    voice: lf.Voice, found: lf.Filter, begin: int, end: int
) -> dict[str, np.ndarray]:
    names, lines, slopes = (
        np.repeat(found.known.names, found.known.taps),
        found.known.lines(begin, end),
        found.slopes(voice, begin, end),
    )
    return {
        source: sum(
            lines[at] * found.filters[:, at].astype(np.complex64)
            for at in np.flatnonzero(np.isin(names, members))
        )
        * slopes
        for source, members in found.known.sources.items()
    }


def heavy(
    voice: lf.Voice,
    ours: np.ndarray,
    both: np.ndarray,
    begin: int,
    end: int,
    followed: np.ndarray | None = None,
) -> np.ndarray:
    followed = both if followed is None else followed
    open_now = (np.abs(ours) ** 2).sum(1) > CLOSED * (np.abs(both) ** 2).sum(1)
    level = lf.smoothed(
        np.abs(ours - followed) ** 2 + NEVER_NEARER * np.abs(followed) ** 2, 3, 5
    )
    return (voice.alive[begin:end] & open_now)[:, None] / np.maximum(level, lf.FAINTEST)


def turned_by_the_head(
    voice: lf.Voice, found: lf.Filter
) -> dict[str, tuple[np.ndarray, list | None]]:
    top, many = (int(np.searchsorted(lf.HERTZ, HEAD_HZ)), -(-voice.count // TOGETHER))
    cross = {
        source: np.zeros((many, top), np.complex128) for source in found.known.sources
    }
    for begin, end in lf.stretches(voice.count):
        ours, parts = (
            lf.spectra(voice.wave, begin, end),
            sung_parts(voice, found, begin, end),
        )
        both = sum(parts.values())
        weight = heavy(voice, ours, both, begin, end)[:, :top]
        for source, part in parts.items():
            np.add.at(
                cross[source],
                np.arange(begin, end) // TOGETHER,
                part[:, :top].conj() * (ours - both + part)[:, :top] * weight,
            )
    made = {}
    for source, one in cross.items():
        late, stillness = head_along(one)
        at = np.interp(
            np.arange(voice.count), (np.arange(many) + 0.5) * TOGETHER - 0.5, late
        )
        told = (
            None
            if stillness is None
            else [
                stillness,
                *(
                    round(1000 * float(edge), 2)
                    for edge in np.quantile(late, (0.05, 0.5, 0.95))
                ),
            ]
        )
        made[source] = (
            np.exp(-2j * np.pi * at[:, None] * lf.HERTZ).astype(np.complex64),
            told,
        )
    return made


def louder_with_time(
    voice: lf.Voice, found: lf.Filter, asked: tuple[int, ...] | str
) -> dict[str, tuple[np.ndarray, list | None]]:
    edges_hz, (groups, loudness_db) = (
        WHOLE if asked == LOUDNESS else asked,
        groups_of(voice),
    )
    starts = np.searchsorted(lf.HERTZ, edges_hz)
    apart = {
        source: np.ones((voice.count, len(edges_hz)), complex)
        for source in found.known.sources
    }
    made = {}
    for _ in range(LEVEL_LOOKS):
        along, size = (
            {
                source: np.zeros((voice.count, len(edges_hz)), kind)
                for source in found.known.sources
            }
            for kind in (complex, float)
        )
        for begin, end in lf.stretches(voice.count):
            ours, parts = (
                lf.spectra(voice.wave, begin, end),
                sung_parts(voice, found, begin, end),
            )
            both, followed = (
                sum(parts.values()),
                sum(
                    (
                        part * over_tones(apart[source][begin:end], edges_hz)
                        for source, part in parts.items()
                    )
                ),
            )
            weight = heavy(voice, ours, both, begin, end, followed)
            for source, part in parts.items():
                power = np.abs(part) ** 2 * weight
                size[source][begin:end] = np.add.reduceat(power, starts, 1)
                along[source][begin:end] = np.add.reduceat(
                    part.conj() * (ours - both) * weight + power, starts, 1
                )
        for source in found.known.sources:
            levels, told = ([], [])
            for at in range(len(edges_hz)):
                values = (along[source][:, at], size[source][:, at])
                level, chosen = best_in_each(
                    groups,
                    [
                        (
                            level_by_loudness(*values, loudness_db)
                            if asked == LOUDNESS
                            else level_along(*values)
                        )
                    ],
                    *values,
                    None if asked == LOUDNESS else level_along,
                )
                levels.append(level.along)
                apart[source][:, at] = level.apart
                told.append(chosen)
            made[source] = (
                over_tones(np.stack(levels, 1), edges_hz),
                told if any(told) else None,
            )
        if not any((told for _, told in made.values())):
            break
    return made


def over_tones(levels: np.ndarray, edges_hz: tuple[int, ...]) -> np.ndarray:
    if len(edges_hz) == 1:
        return np.repeat(levels, lf.BINS, 1).astype(np.complex64)
    ends = np.append(edges_hz[1:], lf.RATE / 2)
    middles, tones = (
        np.log2((np.asarray(edges_hz) + ends) / 2),
        np.log2(np.maximum(lf.HERTZ, 1)),
    )
    above = np.clip(np.searchsorted(middles, tones), 1, len(middles) - 1)
    part = np.clip(
        (tones - middles[above - 1]) / (middles[above] - middles[above - 1]), 0, 1
    )
    return (levels[:, above - 1] * (1 - part) + levels[:, above] * part).astype(
        np.complex64
    )


def louder_by(wave: np.ndarray, gains: np.ndarray) -> np.ndarray:
    sound = lf.Sound(len(wave))
    for begin, end in lf.stretches(len(gains)):
        sound.add(lf.spectra(wave, begin, end) * gains[begin:end], begin)
    return sound.whole(len(wave))


def better(voice: lf.Voice, before: lf.Filter, after: lf.Filter) -> bool:
    groups, _ = groups_of(voice)
    gains, size = (np.zeros((2, voice.count)), np.zeros(voice.count))
    for begin, end in lf.stretches(voice.count):
        ours, (was, now) = (
            lf.spectra(voice.wave, begin, end),
            (
                sum(sung_parts(voice, found, begin, end).values())
                for found in (before, after)
            ),
        )
        weight = heavy(voice, ours, was, begin, end)
        size[begin:end] = (np.abs(was) ** 2 * weight).sum(1)
        for at, part in enumerate((was, now)):
            gains[at, begin:end] = (
                (2 * (ours * part.conj()).real - np.abs(part) ** 2) * weight
            ).sum(1)
    apart = [
        float(
            (gains[1] - gains[0])[groups == group].sum() / size[groups == group].sum()
        )
        for group in GROUPS
        if size[groups == group].sum() > GROUP_LEAST
    ]
    return bool(apart) and float(np.mean(apart)) > 0


def with_levels(
    voice: lf.Voice,
    found: lf.Filter,
    learn: Callable[[lf.Voice, lf.Known, lf.Filter, ThreadPoolExecutor], lf.Filter],
    pool: ThreadPoolExecutor,
) -> tuple[lf.Filter, dict]:
    first, told = (found.known, defaultdict(list))
    whole = {
        source: np.ones((voice.count, lf.BINS), np.complex64)
        for source in first.sources
    }
    for asked in ROUNDS_OF_LEVEL:
        steps = (
            turned_by_the_head(voice, found)
            if asked == HEAD
            else louder_with_time(voice, found, asked)
        )
        if not any((chosen for _, chosen in steps.values())):
            continue
        tried = {source: whole[source] * gains for source, (gains, _) in steps.items()}
        of = {
            name: tried[source]
            for source, members in first.sources.items()
            for name in members
        }
        louder = replace(
            first,
            waves=tuple(
                (
                    louder_by(wave, of[name])
                    for name, wave in zip(first.names, first.waves, strict=False)
                )
            ),
        )
        after = learn(
            voice,
            louder,
            lf.Filter(louder, found.filters, found.sung, found.paused, found.learned),
            pool,
        )
        if not better(voice, found, after) or holds_singer(
            singer_held(voice, after.known, pool)
        ):
            continue
        found, whole = (after, tried)
        for source, (_, chosen) in steps.items():
            told[source].append([asked if isinstance(asked, str) else "level", chosen])
    return (found, dict(told))


def learned_in_the_singing_too(found: lf.Filter) -> lf.Filter:
    return replace(
        found,
        paused=replace(
            found.paused,
            slope=np.where(
                found.paused.slope > 0, found.paused.slope, found.sung.slope
            ),
        ),
    )


def held_down(voice: lf.Voice, parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    alive = {source: lf.only_alive(voice, part) for source, part in parts.items()}
    count = -(-len(voice.wave) // SHORT)
    ours, theirs = (
        lf.moved(wave, 0, count * SHORT).reshape(count, SHORT).astype(np.float64)
        for wave in (voice.wave, sum(alive.values()))
    )

    def around(values):
        return uniform_filter1d(values.sum(1), SHORTS, mode="nearest")

    before, both, size = (
        np.maximum(around(ours**2), 1e-14),
        around(ours * theirs),
        np.maximum(around(theirs**2), 1e-16),
    )
    louder = 10 * np.log10(np.maximum(before - 2 * both + size, 1e-14) / before)
    held = np.clip((louder - LOUDER_DB[0]) / (LOUDER_DB[1] - LOUDER_DB[0]), 0, 1)
    share = np.interp(
        np.arange(len(voice.wave)),
        (np.arange(count) + 0.5) * SHORT,
        uniform_filter1d(
            1 - held * (1 - np.clip(both / size, 0, 1)), SHORTS // 2, mode="nearest"
        ),
    )
    return {source: (part * share).astype(np.float32) for source, part in alive.items()}


def rests_in(voice: lf.Voice) -> np.ndarray:
    pieces, number, run = (np.full(voice.count, -1), 0, 0)
    for at, still in enumerate(voice.quiet):
        run = run + 1 if still else 0
        number += run % REST_FRAMES == 1
        if still:
            pieces[at] = number
    return pieces


def higher_by(before: np.ndarray, after: np.ndarray, pieces: np.ndarray) -> np.ndarray:
    powers = np.zeros((2, int(pieces.max()) + 1, len(lf.STARTS)))
    for begin, end in lf.stretches(len(pieces)):
        inside = pieces[begin:end] >= 0
        for power, wave in zip(powers, (before, after), strict=False):
            np.add.at(
                power,
                pieces[begin:end][inside],
                np.add.reduceat(
                    np.abs(lf.spectra(wave, begin, end)[inside]) ** 2, lf.STARTS, 1
                ),
            )
    return 10 * np.log10((powers[1] + lf.FAINTEST) / (powers[0] + lf.FAINTEST))


def no_rest_higher(
    voice: lf.Voice, parts: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    pieces = rests_in(voice)
    if pieces.max() < 0 or not parts:
        return parts
    for look in range(REST_LOOKS):
        whole = sum(parts.values())
        higher = higher_by(voice.wave, voice.wave - whole, pieces) > HIGHER_DB / 2
        if not higher.any():
            break
        share = np.ones(higher.shape)
        cross, size = (np.zeros(higher.shape), np.zeros(higher.shape))
        for begin, end in lf.stretches(voice.count):
            inside = pieces[begin:end] >= 0
            ours, theirs = (
                lf.spectra(wave, begin, end)[inside] for wave in (voice.wave, whole)
            )
            np.add.at(
                cross,
                pieces[begin:end][inside],
                np.add.reduceat((ours * theirs.conj()).real, lf.STARTS, 1),
            )
            np.add.at(
                size,
                pieces[begin:end][inside],
                np.add.reduceat(np.abs(theirs) ** 2, lf.STARTS, 1),
            )
        wider = max(0, look - 2)
        share[higher] = (
            np.clip(cross / np.maximum(size, 1e-30), 0, 1)[higher] if not wider else 0
        )
        by_frame = np.where(
            (pieces >= 0)[:, None], share[np.maximum(pieces, 0)], 1
        ).astype(np.float32)
        if wider:
            by_frame = minimum_filter(by_frame, (2 * wider + 1, 3), mode="nearest")
        spread = np.stack(
            [np.repeat(row, np.diff(np.append(lf.STARTS, lf.BINS))) for row in by_frame]
        )
        parts = {source: louder_by(part, spread) for source, part in parts.items()}
    return parts


def ensure_no_rest_higher(
    voice: lf.Voice, before: np.ndarray, after: np.ndarray
) -> float:
    pieces = rests_in(voice)
    most = float(higher_by(before, after, pieces).max()) if pieces.max() >= 0 else 0.0
    if most > HIGHER_DB:
        raise ValueError(f"a rest stands {most:.2f} dB higher than before")
    return most


def singer_held(
    voice: lf.Voice, known: lf.Known, pool: ThreadPoolExecutor
) -> dict[str, tuple[float, float]]:
    singer, groups, told = (
        lf.moved(voice.wave, -round(lf.AHEAD_S * lf.RATE), len(voice.wave)),
        np.arange(voice.count) // lf.CHUNK % lf.FOLDS,
        {},
    )
    for source, members in known.sources.items():
        sound = np.mean(
            [
                wave
                for name, wave in zip(known.names, known.waves, strict=False)
                if name in members
            ],
            0,
        )
        listens, found = lf.singer_to(sound, voice, singer, voice.sings, pool)
        sung, _ = lf.sums_of(listens, found.known, found, groups, pool)
        gram, cross = (
            sung.gram.astype(np.complex128),
            sung.cross.astype(np.complex128),
        )
        gain = np.convolve(
            (np.abs(found.filters) ** 2).sum(1), np.ones(GAIN_BINS) / GAIN_BINS, "same"
        )
        apart = (
            lf.fitted(gram.sum(0) - gram, cross.sum(0) - cross)
            * (gain < LOUDEST_IN_A_SOURCE**2)[:, None]
        )
        held = lf.held_out(*sung.gained(apart), sung.power)
        told[source] = (held.alike, held.alike_sure)
    return told


def holds_singer(told: dict[str, tuple[float, float]]) -> bool:
    return any(
        (
            alike > lf.SINGER_ALIKE and sure > lf.SINGER_SURE
            for alike, sure in told.values()
        )
    )


def under_the_singing(voice: lf.Voice, taken: np.ndarray) -> float:
    count = len(taken) // lf.HOP
    ours, theirs = (
        np.square(
            wave[: count * lf.HOP].reshape(count, lf.HOP).astype(np.float64)
        ).mean(1)
        for wave in (voice.wave, taken)
    )
    sung = voice.sings[:count]
    return float(lf.db(theirs[sung].sum() / max(ours[sung].sum(), 1e-20)))


def whole_parts(voice: lf.Voice, found: lf.Filter) -> dict[str, np.ndarray]:
    names = np.repeat(found.known.names, found.known.taps)
    return {
        source: lf.taken_by(
            voice,
            replace(found, filters=found.filters * np.isin(names, members)),
            whole=True,
        )
        for source, members in found.known.sources.items()
    }


@dataclass(frozen=True)
class Taken:
    by_filter: np.ndarray
    by_mask: np.ndarray
    sources: dict[str, np.ndarray]
    take: Take | None
    told: dict

    @property
    def whole(self) -> np.ndarray:
        return self.by_filter + self.by_mask


@dataclass(frozen=True)
class NoiseStep:
    left: np.ndarray
    through: Callable[[np.ndarray], np.ndarray]


def headphones_of(  # noqa: PLR0915
    wave: np.ndarray,
    pauses: list[tuple[float, float]],
    waves: dict[str, np.ndarray],
    pool: ThreadPoolExecutor,
    noise: NoiseStep | None = None,
    taps: int = TAPS,
    follows: bool = False,
    from_pauses: bool = False,
) -> Taken:
    noise = noise or NoiseStep(wave, lambda leak: leak)
    listens, nothing = (lf.voice_of(wave), np.zeros(len(wave), np.float32))
    quiet = paused(listens, pauses)
    sources, told = sources_of(quiet, waves)
    found, by_filter, about, there = (None, nothing, {"way": "none"}, dict(sources))
    for _ in range(ROUNDS if sources else 0):
        found = long_filter(listens, sources, taps, pool)
        parts = lf.alike_by_source(listens, found, pool)
        sure = {
            name: sources[name]
            for name, (alike, held) in parts.items()
            if alike > lf.SOURCE_ALIKE and held > lf.SOURCE_SURE
        }
        about = {
            "taps": taps,
            "alike": {
                name: [round(alike, 2), round(held, 1)]
                for name, (alike, held) in parts.items()
            },
        }
        if not sure:
            break
        if len(sure) < len(sources):
            found = long_filter(listens, sure, taps, pool)
        rest = wave - held_down(listens, {"all": lf.taken_by(listens, found)})["all"]
        more, seen = sources_of(
            replace(quiet, wave=rest),
            {name: one for name, one in waves.items() if name not in sure},
        )
        told |= {name: {**row, "after_the_first": True} for name, row in seen.items()}
        sources, there = (sure, there | more)
        if not more:
            break
        sources = sure | more
    if not sources:
        return Taken(nothing, nothing, {}, None, {"sources": told, **about})
    widths = {}
    if follows and (not holds_singer(singer_held(listens, found.known, pool))):
        found, widths = with_levels(listens, found, lf.one_filter, pool)
        found = learned_in_the_singing_too(found)
    way, parts, more_told = leaks.way_for(listens, lf.Song(found, {}, {}), None, pool)
    more_told["level_over_s"] = widths
    singer = singer_held(listens, found.known, pool) if parts else {}
    by_all = sum(held_down(listens, parts).values()) if parts else nothing
    more_told["under_the_singing_db"] = round(under_the_singing(listens, by_all), 1)
    refused = holds_singer(singer) and more_told["under_the_singing_db"] > HARMLESS_DB
    more_told["singer_in_the_source"] = {
        name: [round(alike, 2), round(held, 1)]
        for name, (alike, held) in singer.items()
    }
    share, spans = nothing_in(len(wave), {name: told[name] for name in sources})
    taken = by_all * share if parts and (not refused) else nothing
    whole = whole_parts(listens, found) if way == "A" and (not refused) else {}
    unsure = {name: one for name, one in there.items() if name not in whole}
    if from_pauses and unsure and (not refused):
        rest = replace(quiet, wave=(wave - taken).astype(np.float32))
        held = pause_filter(rest, unsure, taps, pool)
        if follows:
            held, widths = with_levels(rest, held, learned_in_pauses, pool)
        mixed = holds_singer(singer_held(listens, held.known, pool))
        more_told["from_pauses"] = {
            "sources": list(unsure),
            "alike": round(held.paused.alike, 2),
            "sure": round(held.paused.alike_sure, 1),
            "holds_the_singer": mixed,
            "level_over_s": widths,
        }
        if (
            held.paused.alike > lf.SOURCE_ALIKE
            and held.paused.alike_sure > lf.SOURCE_SURE
            and (not mixed)
        ):
            taken = (
                taken
                + sum(held_down(rest, leaks.parts_by_filter(rest, held)).values())
                * nothing_in(len(wave), {name: told[name] for name in unsure})[0]
            )
            whole, way = (
                whole | whole_parts(rest, held),
                "pauses" if way == "none" else f"{way} and pauses",
            )
    asked = replace(listens, wave=noise.left)
    by_filter = (
        no_rest_higher(asked, {"all": noise.through(taken)})["all"]
        if np.any(taken)
        else nothing
    )
    more_told["kept_back_db"] = (
        round(
            float(
                lf.db(
                    np.square(noise.through(taken) - by_filter).mean()
                    / max(np.square(by_filter).mean(), 1e-20)
                )
            ),
            1,
        )
        if np.any(by_filter)
        else None
    )
    heard = {name: noise.through(part) for name, part in whole.items()} or sources
    rest = noise.left - by_filter
    take = learned(quiet, rest, known_of(heard, 1), np.ones(listens.count, bool))
    by_mask = (
        beside_the_filter(quiet, rest, known_of(heard, 1), [take]) if take else nothing
    )
    more_told["nothing_taken_in"] = spans
    more_told["highest_rest_db"] = round(
        ensure_no_rest_higher(asked, noise.left, noise.left - by_filter - by_mask), 2
    )
    bins = (
        {
            name: round(float((share[8:750] > 0).mean()), 2)
            for name, share in zip(heard, shares_by_bin(take.loudness), strict=False)
        }
        if take
        else {}
    )
    return Taken(
        by_filter,
        by_mask,
        heard,
        take,
        {
            "sources": told,
            **about,
            **more_told,
            "way": way,
            "refused": refused,
            "bins_with_a_share": bins,
        },
    )
