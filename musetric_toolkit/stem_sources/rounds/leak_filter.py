# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d

from musetric_toolkit.stem_sources.rounds.explained_leak import by_ear

if TYPE_CHECKING:
    from collections.abc import Iterator
    from concurrent.futures import ThreadPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
RATE = 44100
SIZE, HOP = (4096, 1024)
BINS = SIZE // 2 + 1
HERTZ = np.fft.rfftfreq(SIZE, 1 / RATE)
EAR = by_ear(np.maximum(HERTZ, 1)).astype(np.float32)
WINDOW = np.hanning(SIZE + 1)[:-1].astype(np.float32)
EDGES_HZ = (
    0,
    100,
    200,
    300,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
    16000,
)
STARTS = np.searchsorted(HERTZ, EDGES_HZ)
HEARD = slice(2, 14)
DEAD, SOUNDS = (1e-05, 0.001)
SINGS_DB = -25.0
STRETCH = 1290
CONTEXT = 12
CHUNK = 86
FOLDS = 10
PART = 128
THREADS = 3
TAPS = 3
PASSES = 4
AHEAD_S = 0.002
SINGER_ALIKE, SINGER_SURE = (0.2, 2.5)
FAINTEST = 1e-12 * SIZE
RIDGE = 1e-05
SURE = 2.5
SOURCE_SURE, SOURCE_ALIKE = (5.0, 0.35)
HELD_S = (4.0, 16.0, 64.0)
REACH_S = 8.0
FLOOR_DB = -12.0
POINTS = 6000
LOUDER_DB = (0.25, 0.5)
STEP, STEPS = (128, 8)
NARROW = np.unique(
    np.concatenate(
        [np.arange(0, 48, 6), np.round(48 * 2 ** (np.arange(0, 34) / 6)).astype(int)]
    )
)
NARROW = NARROW[NARROW < BINS]
NARROW_MIDDLE = (NARROW + np.append(NARROW[1:], BINS)) / 2


def db(ratio) -> np.ndarray:
    return 10 * np.log10(np.maximum(ratio, 1e-20))


def frame_count(length: int) -> int:
    return -(-length // HOP) + 3


def moved(wave: np.ndarray, late: int, length: int) -> np.ndarray:
    made = np.zeros(length, np.float32)
    begin, first = (max(0, late), max(0, -late))
    size = min(length - begin, len(wave) - first)
    if size > 0:
        made[begin : begin + size] = wave[first : first + size]
    return made


def spectra(wave: np.ndarray, begin: int = 0, end: int | None = None) -> np.ndarray:
    end = frame_count(len(wave)) if end is None else end
    first = begin * HOP - (SIZE - HOP)
    piece = moved(
        wave[max(first, 0) : max(first, 0) + (end - begin) * HOP + SIZE],
        max(-first, 0),
        (end - begin - 1) * HOP + SIZE,
    )
    frames = np.lib.stride_tricks.sliding_window_view(piece, SIZE)[::HOP]
    return np.concatenate(
        [
            np.fft.rfft(frames[at : at + 256] * WINDOW).astype(np.complex64)
            for at in range(0, end - begin, 256)
        ]
    )


class Sound:

    def __init__(self, length: int):
        self.made = np.zeros(length + 2 * SIZE + 4 * HOP)

    def add(self, spectrum: np.ndarray, begin: int) -> None:
        frames = np.fft.irfft(spectrum, SIZE) * WINDOW / 1.5
        for at, frame in enumerate(frames, begin):
            self.made[at * HOP : at * HOP + SIZE] += frame

    def whole(self, length: int) -> np.ndarray:
        return self.made[SIZE - HOP : SIZE - HOP + length].astype(np.float32)


def stretches(count: int) -> Iterator[tuple[int, int]]:
    for begin in range(0, count, STRETCH):
        yield (begin, min(begin + STRETCH, count))


def smoothed(power: np.ndarray, frames: int, bins: int) -> np.ndarray:
    return np.maximum(
        uniform_filter(power.astype(np.float32), (frames, bins), mode="nearest"), 0
    )


@dataclass(frozen=True)
class Voice:
    wave: np.ndarray
    alive: np.ndarray
    sings: np.ndarray
    level: np.ndarray
    loud: float

    @property
    def quiet(self) -> np.ndarray:
        return self.alive & ~self.sings

    @property
    def count(self) -> int:
        return len(self.alive)


def voice_of(wave: np.ndarray) -> Voice:
    count, step = (frame_count(len(wave)), 256)
    padded = moved(wave, SIZE - HOP, SIZE + count * HOP)
    steps = padded[: len(padded) // step * step].reshape(-1, step)
    dead = np.concatenate([[0], np.cumsum(np.abs(steps).max(1) <= DEAD)])
    power = np.concatenate([[0], np.cumsum((steps.astype(np.float64) ** 2).mean(1))])
    at, size = (np.arange(count) * (HOP // step), SIZE // step)
    level = np.convolve((power[at + size] - power[at]) / size, np.ones(3) / 3, "same")
    sounding = level > SOUNDS**2
    loud = (
        float(np.percentile(level[sounding], 90))
        if sounding.any()
        else float(level.max())
    )
    alive = dead[at + size] == dead[at]
    return Voice(
        wave, alive, alive & (level > loud * 10 ** (SINGS_DB / 10)), level, loud
    )


@dataclass(frozen=True)
class Known:
    names: tuple[str, ...]
    waves: tuple[np.ndarray, ...]
    taps: int = TAPS
    fast: float = 0.0
    voices: tuple[str, ...] = ()

    @property
    def sources(self) -> dict[str, list[str]]:
        song = [name for name in self.names if name not in self.voices]
        return ({"song": song} if song else {}) | {name: [name] for name in self.voices}

    def only(self, sources: list[str]) -> Known:
        kept = [
            at
            for at, name in enumerate(self.names)
            if any(name in self.sources[source] for source in sources)
        ]
        return Known(
            tuple(self.names[at] for at in kept),
            tuple(self.waves[at] for at in kept),
            self.taps,
            self.fast,
            tuple(name for name in self.voices if name in sources),
        )

    @property
    def size(self) -> int:
        return len(self.waves) * self.taps

    def lines(self, begin: int, end: int) -> list[np.ndarray]:
        before = max(begin - self.taps + 1, 0)
        found = []
        for wave in self.waves:
            spectrum = spectra(wave, before, end)
            if self.fast:
                at = (np.arange(before, end) - frame_count(len(wave)) / 2) * HOP / RATE
                spectrum = spectrum * np.exp(
                    -2j * np.pi * 1e-06 * self.fast * at[:, None] * HERTZ
                ).astype(np.complex64)
            spectrum = np.pad(spectrum, ((self.taps - 1 - (begin - before), 0), (0, 0)))
            found += [
                spectrum[self.taps - 1 - tap : len(spectrum) - tap]
                for tap in range(self.taps)
            ]
        return found


def fitted(gram: np.ndarray, cross: np.ndarray) -> np.ndarray:
    size = np.sqrt(np.maximum(np.einsum("...pp->...p", gram).real, 1e-30))
    even = gram / (size[..., :, None] * size[..., None, :]) + RIDGE * np.eye(
        gram.shape[-1]
    )
    return np.linalg.solve(even, (cross / size)[..., None])[..., 0] / size


@dataclass
class Sums:
    gram: np.ndarray
    cross: np.ndarray
    power: np.ndarray

    def gained(self, filters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        along = (filters.conj() * self.cross).sum(-1).real
        size = (
            (filters.conj() * np.matmul(self.gram, filters[..., None])[..., 0])
            .sum(-1)
            .real
        )
        return (along, size)


@dataclass(frozen=True)
class Held:
    slope: np.ndarray
    sure: np.ndarray
    gain: float
    falls: np.ndarray
    fall: float
    alike: float
    alike_sure: float


def held_out(along: np.ndarray, size: np.ndarray, power: np.ndarray) -> Held:
    ours, theirs = (np.add.reduceat(part, STARTS, 1) for part in (along, size))
    slope = ours.sum(0) / np.maximum(theirs.sum(0), 1e-30)
    apart = ours - theirs * slope
    error = np.sqrt(
        (apart**2).sum(0) * len(ours) / max(len(ours) - 1, 1)
    ) / np.maximum(theirs.sum(0), 1e-30)
    sure = slope / np.maximum(error, 1e-09)
    kept = np.where(sure > SURE, np.clip(slope, 0, 1), 0)
    gained, whole = (
        (2 * ours * kept - theirs * kept**2).sum(0),
        np.maximum(np.add.reduceat(power, STARTS), 1e-30),
    )

    def left(part, of):
        return -db(1 - np.minimum(part / of, 0.9999))

    together, size_of = (ours[:, HEARD].sum(1), theirs[:, HEARD].sum(1))
    alike = float(together.sum() / max(size_of.sum(), 1e-30))
    alike_error = float(
        np.sqrt(
            ((together - size_of * alike) ** 2).sum()
            * len(ours)
            / max(len(ours) - 1, 1)
        )
        / max(size_of.sum(), 1e-30)
    )
    return Held(
        kept,
        sure,
        float(gained.sum()),
        left(gained, whole),
        float(left(gained.sum(), whole.sum())),
        alike,
        alike / max(alike_error, 1e-09),
    )


def over_bins(by_band: np.ndarray) -> np.ndarray:
    middle = (STARTS + np.append(STARTS[1:], BINS)) / 2
    return np.interp(np.arange(BINS), middle, by_band).astype(np.float32)


@dataclass(frozen=True)
class Filter:
    known: Known
    filters: np.ndarray
    sung: Held
    paused: Held
    learned: str = ""
    halves: tuple[np.ndarray, ...] = ()

    def slopes(self, voice: Voice, begin: int, end: int) -> np.ndarray:
        share = np.convolve(
            voice.sings.astype(np.float32), np.ones(9, np.float32) / 9, "same"
        )[begin:end, None]
        share = np.clip(share * 2, 0, 1)
        return share * over_bins(self.sung.slope) + (1 - share) * over_bins(
            self.paused.slope
        )

    def of(self, lines: list[np.ndarray], begin: int) -> np.ndarray:
        if self.filters.ndim == 2:
            return sum(
                (
                    line * tap
                    for line, tap in zip(
                        lines, self.filters.T.astype(np.complex64), strict=False
                    )
                )
            )
        many = len(self.filters)
        at = np.clip(
            (np.arange(begin, begin + len(lines[0])) + 0.5) / CHUNK - 0.5, 0, many - 1
        )
        low = np.minimum(at.astype(int), max(many - 2, 0))
        part = (at - low).astype(np.float32)[:, None]
        made = 0
        for tap, line in enumerate(lines):
            ours = self.filters[:, :, tap].astype(np.complex64)
            made = made + line * (
                ours[low] * (1 - part) + ours[np.minimum(low + 1, many - 1)] * part
            )
        return made


def taken_by(voice: Voice, found: Filter, whole: bool = False) -> np.ndarray:
    sound = Sound(len(voice.wave))
    for begin, end in stretches(voice.count):
        made = found.of(found.known.lines(begin, end), begin)
        sound.add(made if whole else made * found.slopes(voice, begin, end), begin)
    return sound.whole(len(voice.wave))


def sums_of(
    voice: Voice,
    known: Known,
    before: Filter | None,
    groups: np.ndarray,
    pool: ThreadPoolExecutor,
) -> tuple[Sums, Sums]:
    many, size = (int(groups.max()) + 1, known.size)
    states = (voice.sings, voice.quiet)
    found = tuple(
        Sums(
            np.zeros((many, BINS, size, size), np.complex64),
            np.zeros((many, BINS, size), np.complex64),
            np.zeros(BINS),
        )
        for _ in states
    )
    for begin, end in stretches(voice.count):
        ours = spectra(voice.wave, begin, end)
        lines = known.lines(begin, end)
        left = ours
        if before is not None:
            left = ours - before.of(
                lines if before.known is known else before.known.lines(begin, end),
                begin,
            ) * before.slopes(voice, begin, end)
        weight = 1 / np.maximum(smoothed(np.abs(left) ** 2, 3, 5), FAINTEST)
        places = [
            [
                (group, rows)
                for group in np.unique(groups[begin:end])
                if len(
                    rows := np.flatnonzero(
                        state[begin:end] & (groups[begin:end] == group)
                    )
                )
            ]
            for state in states
        ]

        def add(at: int) -> None:
            bins = slice(at, at + PART)
            theirs = np.stack([line[:, bins].T for line in lines], 2)  # noqa: B023
            mine, heavy = (ours[:, bins].T, weight[:, bins].T)  # noqa: B023
            for sums, by_group in zip(found, places, strict=False):  # noqa: B023
                for group, rows in by_group:
                    here = theirs[:, rows]
                    weighed = (here.conj() * heavy[:, rows, None]).transpose(0, 2, 1)
                    sums.gram[group, bins] += np.matmul(weighed, here)
                    sums.cross[group, bins] += np.matmul(weighed, mine[:, rows, None])[
                        ..., 0
                    ]
                    sums.power[bins] += (
                        heavy[:, rows] * np.abs(mine[:, rows]) ** 2
                    ).sum(1)

        list(pool.map(add, range(0, BINS, PART)))
    return found


def one_filter(
    voice: Voice, known: Known, before: Filter | None, pool: ThreadPoolExecutor
) -> Filter:
    groups = np.arange(voice.count) // CHUNK % FOLDS
    sung, paused = sums_of(voice, known, before, groups, pool)
    best = None
    for name, use in (("all", (sung, paused)), ("sung", (sung,))):
        gram, cross = (
            sum(getattr(part, what).astype(np.complex128) for part in use)
            for what in ("gram", "cross")
        )
        apart = fitted(gram.sum(0) - gram, cross.sum(0) - cross)
        under, between = (
            held_out(*sung.gained(apart), sung.power),
            held_out(*paused.gained(apart), paused.power),
        )
        if best is None or under.gain > best.sung.gain * 1.02:
            halves = tuple(
                fitted(gram[half::2].sum(0), cross[half::2].sum(0)) for half in (0, 1)
            )
            best = Filter(
                known, fitted(gram.sum(0), cross.sum(0)), under, between, name, halves
            )
    return best


@dataclass(frozen=True)
class Agreed:
    under_db: float | None
    left_db: float | None


def agreed(voice: Voice, found: Filter) -> dict[str, Agreed]:
    names = np.repeat(found.known.names, found.known.taps)
    sources = {
        name: np.isin(names, members) for name, members in found.known.sources.items()
    }
    both, apart, ours = (dict.fromkeys(sources, 0.0), dict.fromkeys(sources, 0.0), 0.0)
    for begin, end in stretches(voice.count):
        rows = voice.sings[begin:end]
        lines, ear = (
            found.known.lines(begin, end),
            EAR * over_bins(found.sung.slope) ** 2,
        )
        ours += float((np.abs(spectra(voice.wave, begin, end)[rows]) ** 2 * EAR).sum())
        for name, inside in sources.items():
            one, two = (
                sum(
                    lines[at][rows] * half[:, at].astype(np.complex64)
                    for at in np.flatnonzero(inside)
                )
                for half in found.halves
            )
            both[name] += float(((one * two.conj()).real * ear).sum())
            apart[name] += float((np.abs(one - two) ** 2 * ear).sum()) / 4
    told = {}
    for name in sources:
        there = both[name] > 0 and ours > 0
        told[name] = Agreed(
            round(float(db(both[name] / ours)), 1) if there else None,
            round(float(db(apart[name] / both[name])), 1) if there else None,
        )
    return told


def alike_by_source(
    voice: Voice, found: Filter, pool: ThreadPoolExecutor
) -> dict[str, tuple[float, float]]:
    groups = np.arange(voice.count) // CHUNK % FOLDS
    sung, paused = sums_of(voice, found.known, found, groups, pool)
    use = (sung,) if found.learned == "sung" else (sung, paused)
    gram, cross = (
        sum(getattr(part, what).astype(np.complex128) for part in use)
        for what in ("gram", "cross")
    )
    apart = fitted(gram.sum(0) - gram, cross.sum(0) - cross)
    names, told = (np.repeat(found.known.names, found.known.taps), {})
    for source, members in found.known.sources.items():
        mine = apart * np.isin(names, members)
        rest = Sums(
            sung.gram,
            sung.cross - np.matmul(sung.gram, (apart - mine)[..., None])[..., 0],
            sung.power,
        )
        held = held_out(*rest.gained(mine), sung.power)
        told[source] = (held.alike, held.alike_sure)
    return told


@dataclass(frozen=True)
class Song:
    filter: Filter
    tried: dict[str, float]
    told: dict[str, tuple[float, float]]


def song_filter(voice: Voice, ways: dict[str, Known], pool: ThreadPoolExecutor) -> Song:
    found = None
    for _ in range(PASSES):
        found = one_filter(voice, next(iter(ways.values())), found, pool)
    tried = {
        name: one_filter(voice, known, found, pool) for name, known in ways.items()
    }
    best = tried[max(tried, key=lambda name: tried[name].sung.gain)]
    told = alike_by_source(voice, best, pool)
    kept = [
        name
        for name, (alike, sure) in told.items()
        if alike > SOURCE_ALIKE and sure > SOURCE_SURE
    ] or ["song"]
    known = best.known if len(kept) == len(told) else best.known.only(kept)
    for _ in range(2):
        best = one_filter(voice, known, best, pool)
    return Song(best, {name: round(one.sung.gain) for name, one in tried.items()}, told)


def singer_to(
    source: np.ndarray,
    voice: Voice,
    singer: np.ndarray,
    sings: np.ndarray,
    pool: ThreadPoolExecutor,
) -> tuple[Voice, Filter]:
    listens, found = (Voice(source, voice.alive, sings, voice.level, voice.loud), None)
    for _ in range(PASSES):
        found = one_filter(listens, Known(("singer",), (singer,)), found, pool)
    return (listens, found)


def singer_in(voice: Voice, known: Known, pool: ThreadPoolExecutor) -> dict[str, Held]:
    singer, told = (moved(voice.wave, -round(AHEAD_S * RATE), len(voice.wave)), {})
    for source, names in known.sources.items():
        sound = np.mean(
            [
                wave
                for name, wave in zip(known.names, known.waves, strict=False)
                if name in names
            ],
            0,
        )
        told[source] = singer_to(sound, voice, singer, voice.sings, pool)[1].sung
    return told


def holds_singer(told: dict[str, Held]) -> bool:
    return any(
        one.alike > SINGER_ALIKE and one.alike_sure > SINGER_SURE
        for one in told.values()
    )


def split_by(voice: Voice, found: Filter) -> Known:
    names, waves = ([], [])
    for name, members in found.known.sources.items():
        inside = np.array([one in members for one in found.known.names]).repeat(
            found.known.taps
        )
        if inside.any():
            part = Filter(found.known, found.filters * inside, found.sung, found.paused)
            names.append(name)
            waves.append(taken_by(voice, part, whole=True))
    return Known(
        tuple(names),
        tuple(waves),
        taps=2,
        voices=tuple(name for name in names if name != "song"),
    )


def moving_filter(
    voice: Voice, still: Filter, fitted_first: Known, pool: ThreadPoolExecutor
) -> tuple[Filter, float | None]:
    if still.sung.alike_sure < SOURCE_SURE:
        return (still, None)
    groups = np.arange(voice.count) // CHUNK
    sung, paused = sums_of(voice, fitted_first, still, groups, pool)
    gram, cross = (
        getattr(sung, what).astype(np.complex128)
        + (0 if still.learned == "sung" else getattr(paused, what))
        for what in ("gram", "cross")
    )
    many, step = (len(gram), CHUNK * HOP / RATE)
    whole = fitted(gram.sum(0), cross.sum(0))
    usual = gram.sum(0) / (many * step)
    near = np.maximum(
        1 - np.abs(np.arange(many)[:, None] - np.arange(many)) * step / REACH_S, 0
    )
    near_gram, near_cross = (np.tensordot(near, part, 1) for part in (gram, cross))
    best = None
    for held in HELD_S:
        prior = usual * held
        pull = np.matmul(prior, whole[..., None])[..., 0]
        apart = fitted(near_gram - gram + prior, near_cross - cross + pull)
        under, between = (
            held_out(*sung.gained(apart), sung.power),
            held_out(*paused.gained(apart), paused.power),
        )
        if best is None or under.gain > best[0].sung.gain:
            best = (
                Filter(
                    fitted_first,
                    fitted(near_gram + prior, near_cross + pull),
                    under,
                    between,
                    still.learned,
                ),
                held,
            )
    return best


def lasting(power: np.ndarray) -> np.ndarray:
    made = power.copy()
    for at in range(1, len(made)):
        np.maximum(made[at], made[at - 1] * 0.5, out=made[at])
    return made


def loudness_of(wave: np.ndarray, begin: int, end: int) -> np.ndarray:
    before = max(begin - CONTEXT, 0)
    return lasting(smoothed(np.abs(spectra(wave, before, end)) ** 2, 3, 3))[
        begin - before :
    ]


@dataclass(frozen=True)
class Loudness:
    shares: np.ndarray
    sure: np.ndarray


def shares_fitted(level: np.ndarray, known: np.ndarray) -> np.ndarray:
    size = np.maximum(known.mean(0), 1e-20)
    even = known / size
    share = np.full(
        known.shape[1], max(float(np.quantile(level, 0.2)), 1e-14) / known.shape[1]
    )
    for turn in range(80):
        guess = even @ share + 1e-14
        fits = level < guess * (20 if turn < 20 else 5)
        share = share * np.sqrt(
            even.T
            @ (fits * level / guess**2)
            / np.maximum(even.T @ (fits / guess), 1e-30)
        )
    return share / size


def unlike(level: np.ndarray, guess: np.ndarray) -> np.ndarray:
    ratio = np.minimum(level / guess, 5)
    return ratio + np.log(guess)


def loudness_fit(
    voice: Voice, wave: np.ndarray, known: Known, seed: int = 0
) -> Loudness:
    draw = np.random.default_rng(seed)
    quiet, sung = (np.flatnonzero(state) for state in (voice.quiet, voice.sings))
    rows = quiet if len(quiet) >= 3 * CHUNK else np.concatenate([quiet, sung])
    ours, theirs, frames = ([], [], [])
    for begin, end in stretches(voice.count):
        here = rows[(rows >= begin) & (rows < end)]
        if len(here):
            here = np.sort(
                draw.choice(
                    here,
                    max(1, min(len(here), POINTS * len(here) // len(rows) + 1)),
                    replace=False,
                )
            )
            places = np.minimum(
                NARROW
                + draw.integers(
                    0, np.diff(np.append(NARROW, BINS)), (len(here), len(NARROW))
                ),
                BINS - 1,
            )

            def pick(power):
                return np.take_along_axis(power[here - begin], places, 1)  # noqa: B023

            ours.append(pick(smoothed(np.abs(spectra(wave, begin, end)) ** 2, 3, 1)))
            theirs.append(
                np.stack([pick(loudness_of(one, begin, end)) for one in known.waves], 2)
            )
            frames.append(here)
    level, powers, at = (
        np.concatenate(ours),
        np.concatenate(theirs),
        np.concatenate(frames),
    )
    fold = at // CHUNK % 2
    shares, sure = (np.zeros((len(NARROW), len(known.waves))), np.zeros(len(NARROW)))
    for band in range(len(NARROW)):
        mine, still = (level[:, band], np.ones((len(level), 1)))
        both = np.concatenate([still, powers[:, band]], 1)
        better = np.zeros(len(level))
        for half in (0, 1):
            learn, tell = (fold != half, fold == half)
            if learn.sum() < 50 or tell.sum() < 50:
                continue
            with_song, without = (
                shares_fitted(mine[learn], both[learn]),
                shares_fitted(mine[learn], still[learn]),
            )
            better[tell] = unlike(mine[tell], still[tell] @ without + 1e-14) - unlike(
                mine[tell], both[tell] @ with_song + 1e-14
            )
        by_chunk = np.bincount(at // CHUNK, better)[np.bincount(at // CHUNK) > 0]
        sure[band] = by_chunk.mean() / max(
            by_chunk.std() / np.sqrt(len(by_chunk)), 1e-12
        )
        shares[band] = shares_fitted(mine, both)[1:]
    return Loudness(shares, sure)


def lowered(
    voice: Voice,
    wave: np.ndarray,
    known: Known,
    loudness: Loudness,
    begin: int,
    end: int,
    floor_db: float = FLOOR_DB,
) -> tuple[np.ndarray, np.ndarray]:
    kept = (
        np.where(np.convolve(loudness.sure > SURE, np.ones(3), "same") >= 2, 1, 0)[
            :, None
        ]
        * loudness.shares
    )
    leak = np.zeros((end - begin, BINS), np.float32)
    for one, share in zip(known.waves, kept.T, strict=False):
        if share.any():
            leak += loudness_of(one, begin, end) * np.interp(
                np.arange(BINS), NARROW_MIDDLE, share
            ).astype(np.float32)
    before, after = (max(begin - CONTEXT, 0), min(end + CONTEXT, voice.count))
    level = smoothed(np.abs(spectra(wave, before, after)) ** 2, 5, 3)[
        begin - before : end - before
    ]
    ratio = np.minimum(leak / np.maximum(level, 1e-20), 1)
    gain = smoothed(np.sqrt(np.maximum(1 - ratio**1.5, 10 ** (floor_db / 10))), 3, 3)
    return (np.where(voice.alive[begin:end, None], gain, 1).astype(np.float32), leak)


def by_loudness(
    voice: Voice, wave: np.ndarray, known: Known, loudness: Loudness
) -> np.ndarray:
    sound = Sound(len(wave))
    for begin, end in stretches(voice.count):
        gain, _ = lowered(voice, wave, known, loudness, begin, end)
        sound.add(spectra(wave, begin, end) * (1 - gain), begin)
    return sound.whole(len(wave))


def only_alive(voice: Voice, taken: np.ndarray) -> np.ndarray:
    step = 64
    count = -(-len(taken) // step)
    dead = (
        np.abs(moved(voice.wave, 0, count * step).reshape(count, step)).max(1)
        <= DEAD / 3
    )
    open_at = np.convolve(dead, np.ones(7), "same") == 0
    shown = np.interp(
        np.arange(len(taken)),
        (np.arange(count) + 0.5) * step,
        np.convolve(open_at, np.ones(3) / 3, "same"),
    )
    return (taken * shown).astype(np.float32)


def never_louder(voice: Voice, taken: np.ndarray) -> np.ndarray:
    count = -(-len(taken) // STEP)
    ours, theirs = (
        moved(wave, 0, count * STEP).reshape(count, STEP).astype(np.float64)
        for wave in (voice.wave, taken)
    )

    def around(values):
        return uniform_filter1d(values.sum(1), STEPS, mode="nearest")

    before, both, size = (
        np.maximum(around(ours**2), 1e-14),
        around(ours * theirs),
        np.maximum(around(theirs**2), 1e-16),
    )
    louder = db(np.maximum(before - 2 * both + size, 1e-14) / before)
    held = np.clip((louder - LOUDER_DB[0]) / (LOUDER_DB[1] - LOUDER_DB[0]), 0, 1)
    share = uniform_filter1d(
        1 - held * (1 - np.clip(both / size, 0, 1)), STEPS // 2, mode="nearest"
    )
    return np.interp(
        np.arange(len(taken)), (np.arange(count) + 0.5) * STEP, share
    ).astype(np.float32)


def only_lower(voice: Voice, taken: np.ndarray) -> np.ndarray:
    shown = only_alive(voice, taken)
    return shown * never_louder(voice, shown)


@dataclass(frozen=True)
class Place:
    late_s: float
    parts_in_a_million: float
    stands: float
    stands_still: float


def place_of(
    voice: Voice,
    wave: np.ndarray,
    late_s: float,
    among: np.ndarray | None = None,
    reaches: tuple[int, ...] = (25, 8, 8, 8),
) -> Place:
    among = voice.alive if among is None else among
    near = moved(wave, round(late_s * RATE), len(wave))
    crosses, at = ([], [])
    ours_all, theirs_all = (np.zeros(BINS), np.zeros(BINS))
    chunk = np.arange(voice.count) // (2 * CHUNK)
    for begin, end in stretches(voice.count):
        ours, theirs = (spectra(voice.wave, begin, end), spectra(near, begin, end))
        weight = among[begin:end, None] / np.maximum(
            smoothed(np.abs(ours) ** 2, 3, 5), FAINTEST
        )
        cross = ours * theirs.conj() * weight
        ours_all += (np.abs(ours) ** 2 * weight).sum(0)
        theirs_all += (np.abs(theirs) ** 2 * weight).sum(0)
        for one in np.unique(chunk[begin:end]):
            crosses.append(cross[chunk[begin:end] == one].sum(0))
            at.append(
                (np.flatnonzero(chunk == one).mean() - voice.count / 2) * HOP / RATE
            )
    used = (HERTZ > 150) & (HERTZ < 8000)
    even = (
        np.stack(crosses)[:, used]
        / np.sqrt(np.maximum(ours_all * theirs_all, 1e-30))[used]
    )
    at, turn = (np.array(at), 2j * np.pi * HERTZ[used])

    def peak(fast: float) -> tuple[float, float]:
        whole = np.zeros(BINS, np.complex128)
        whole[used] = (even * np.exp(turn * fast * 1e-06 * at[:, None])).sum(0)
        course = np.abs(np.fft.irfft(whole, 4 * SIZE))
        top = int(course.argmax())
        return (
            float(course[top] / np.sqrt((course**2).mean())),
            ((top + 2 * SIZE) % (4 * SIZE) - 2 * SIZE) / 4 / RATE,
        )

    still, middle, step = (peak(0.0), 0.0, 4.0)
    best = (still[0], 0.0, still[1])
    for reach in reaches:
        tried = [
            (*peak(middle + step * turn_by)[:1], middle + step * turn_by)
            for turn_by in range(-reach, reach + 1)
        ]
        top = max(tried)
        if top[0] > best[0]:
            best = (top[0], top[1], peak(top[1])[1])
        middle, step = (best[1], step / 4)
    return Place(late_s + best[2], best[1], best[0], still[0])
