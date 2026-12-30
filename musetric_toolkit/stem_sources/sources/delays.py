# ruff: noqa: PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.ndimage import maximum_filter1d, uniform_filter1d

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.locations import STEM_PROJECT

HERE = STEM_PROJECT / "tools" / "sources"
LONG, SHORT, HOP, EVEN = (16384, 8192, 4096, 41)
LAGS_S, TONES_HZ, FINER = ((-0.12, 0.12), (250, 7000), 2)
PIECE_S, LEAST_REST_S, FADE_S = (3.0, 0.12, 0.01)
SELDOM, STANDS, WANDERS_S, NEAR_S, BESIDE_S, LOBE = (
    0.1,
    5.0,
    0.0003,
    7e-05,
    0.0015,
    0.6,
)
MOST, ANOTHER, WITNESSES, STRONG, SAME_S = (30.0, 22.0, 50.0, 0.4, 0.00015)
BY_CHANCE, LEAST_SAID, MOST_SAID, MOST_IN_A_PLACE = (156.0, -3.0, 6.0, 7.0)
LOOK_S = 0.003
BACK, DOUBT, SEAM_SURE, HEAD_S = (8.0, 8.0, 4.0, 0.001)
AHEAD_S, SEAM_S = (0.002, 0.02)
TONES = np.arange(LONG // 2 + 1) * lf.RATE / LONG
STEPS = np.arange(round(LAGS_S[0] * lf.RATE), round(LAGS_S[1] * lf.RATE) + 1)
BANDS = np.searchsorted(TONES, (250, 500, 800, 1200, 1800, 2600, 3600, 5000, 7000))
WANDERS, NEAR, BESIDE = (
    2 * round(by * lf.RATE) + 1 for by in (WANDERS_S, NEAR_S, BESIDE_S)
)


@dataclass(frozen=True)
class Piece:
    begin_s: float
    end_s: float
    alike: np.ndarray
    own: np.ndarray
    chance: float

    def height(self, finer: int = 1) -> np.ndarray:
        steps = np.arange(STEPS[0] * finer, STEPS[-1] * finer + 1)
        return finer * irfft(self.alike, finer * LONG)[steps] / self.chance


@dataclass(frozen=True)
class Delays:
    takes: tuple[tuple[float, float, float], ...]
    unsure: tuple[tuple[float, float], ...]
    said: float

    @property
    def heard(self) -> bool:
        return self.said > BY_CHANCE


def even(sound: np.ndarray) -> np.ndarray:
    return np.sqrt(uniform_filter1d(np.abs(sound) ** 2, EVEN, axis=1) + 1e-09)


def flat_window() -> np.ndarray:
    edge = np.sin(np.linspace(0, np.pi / 2, LONG // 16)) ** 2
    return np.r_[edge, np.ones(LONG - 2 * len(edge)), edge[::-1]].astype(np.float32)


def alike_in(
    ours: np.ndarray, theirs: np.ndarray, windows: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    total, own = (np.zeros(len(TONES), np.complex128), np.zeros(len(TONES)))
    frames = [sliding_window_view(wave, LONG)[::HOP] for wave in (ours, theirs)]
    for at in range(0, len(frames[0]), 16):
        mine, known = (
            np.fft.rfft(part[at : at + 16] * window, axis=1)
            for part, window in zip(frames, windows, strict=False)
        )
        alive = (np.abs(mine).mean(1) > 0.0003) & (np.abs(known).mean(1) > 0.001)
        over_mine, over_known = (even(mine), even(known))
        weight = np.minimum(over_known / over_mine, 1)
        total += (mine * known.conj() / (over_mine * over_known) * weight)[alive].sum(0)
        own += (np.abs(known) ** 2 / over_known**2 * weight)[alive].sum(0)
    inside = (TONES_HZ[0] < TONES) & (TONES_HZ[1] > TONES)
    return (
        np.where(inside, total, 0).astype(np.complex64),
        np.where(inside, own, 0).astype(np.float32),
    )


def rests_of(voice: lf.Voice) -> list[tuple[float, float]]:
    edges = np.flatnonzero(np.diff(np.r_[0, voice.quiet.astype(np.int8), 0]))
    frame = lf.HOP / lf.RATE
    return [
        (start * frame, stop * frame)
        for start, stop in edges.reshape(-1, 2)
        if (stop - start) * frame > LEAST_REST_S
    ]


def cut(wave: np.ndarray, begin: int, end: int) -> np.ndarray:
    return lf.moved(wave, -begin, end - begin)


def alone(wave: np.ndarray, begin: int, end: int) -> np.ndarray:
    piece, fade = (cut(wave, begin, end), round(FADE_S * lf.RATE))
    share = np.minimum(np.arange(len(piece)), np.arange(len(piece))[::-1]) / fade
    return piece * np.minimum(share, 1).astype(np.float32)


def pieces_of(voice: lf.Voice, source: np.ndarray) -> list[Piece]:
    whole = np.hanning(LONG).astype(np.float32)
    narrow = np.pad(np.hanning(SHORT), (LONG - SHORT) // 2).astype(np.float32)
    spans = [
        (at, min(at + PIECE_S, len(voice.wave) / lf.RATE), False)
        for at in np.arange(0, len(voice.wave) / lf.RATE - 0.5, PIECE_S)
    ]
    spans += [(start, stop, True) for start, stop in rests_of(voice)]
    pieces = []
    for start, stop, rest in sorted(spans):
        begin, end = (round(start * lf.RATE), round(stop * lf.RATE))
        room = LONG - HOP // 2 if rest else LONG // 2
        ours = (
            np.pad(alone(voice.wave, begin, end), room)
            if rest
            else cut(voice.wave, begin - room, end + room)
        )
        windows = (narrow, flat_window()) if rest else (whole, whole)
        found, own = alike_in(ours, cut(source, begin - room, end + room), windows)
        if not found.any():
            continue
        height = np.abs(irfft(found, LONG)[STEPS])
        chance = max(
            1.4826 * float(np.median(height)),
            float(np.quantile(height, 0.95)) / 1.96,
            1e-09,
        )
        pieces.append(Piece(start, stop, found, own, chance))
    return pieces


def stands_there(height: np.ndarray, wide: int = WANDERS) -> np.ndarray:
    size = np.abs(height)
    near = maximum_filter1d(
        np.where(size > LOBE * maximum_filter1d(size, BESIDE), size, 0), wide
    )
    return np.minimum(
        np.log(
            1 - SELDOM + SELDOM * np.exp(np.minimum(STANDS * near - STANDS**2 / 2, 60))
        ),
        MOST,
    )


def path_of(there: list[np.ndarray], price: float = ANOTHER) -> list[int]:
    best, came = (there[0], [])
    for piece in there[1:]:
        top = int(best.argmax())
        jumps = best < best[top] - price
        came.append(np.where(jumps, top, np.arange(len(best))))
        best = np.where(jumps, best[top] - price, best) + piece
    path = [int(best.argmax())]
    for back in reversed(came):
        path.append(int(back[path[-1]]))
    return path[::-1]


def likely(height: float) -> float:
    return float(
        np.log(1 - SELDOM + SELDOM * np.exp(min(STANDS * height - STANDS**2 / 2, 60)))
    )


def seam_between(
    voice: np.ndarray,
    source: np.ndarray,
    begin_s: float,
    end_s: float,
    lags: tuple[int, int],
) -> tuple[float, float, float]:
    whole = np.hanning(LONG).astype(np.float32)
    starts, sides = (
        np.arange(round(begin_s * lf.RATE), round(end_s * lf.RATE), HOP),
        [],
    )
    for at in starts:
        here = slice(int(at) - LONG // 2, int(at) + LONG // 2)
        sound = np.abs(
            irfft(
                alike_in(
                    cut(voice, here.start, here.stop),
                    cut(source, here.start, here.stop),
                    (whole, whole),
                )[0],
                LONG,
            )
        )
        chance = max(1.4826 * float(np.median(sound[STEPS])), 1e-09)
        first, second = (
            likely(
                sound[np.arange(lag - NEAR // 2, lag + NEAR // 2 + 1)].max() / chance
            )
            for lag in lags
        )
        sides.append(min(first, MOST) - min(second, MOST))
    told = np.cumsum(np.r_[0, sides])
    sure = np.flatnonzero(told >= told.max() - SEAM_SURE)
    return tuple(
        begin_s + at * HOP / lf.RATE
        for at in (int(told.argmax()), int(sure[0]) - 1, int(sure[-1]) + 1)
    )


def summed(
    pieces: list[Piece], there: list[np.ndarray], lag: int, finer: int = 1
) -> np.ndarray:
    sure = [
        1 - np.exp(np.log(1 - SELDOM) - max(float(one[lag]), np.log(1 - SELDOM)))
        for one in there
    ]
    total = np.abs(
        sum(
            (
                share * piece.height(finer)
                for share, piece in zip(sure, pieces, strict=False)
            )
        )
    )
    return maximum_filter1d(total, NEAR) if finer == 1 else total


def told_by(there: list[np.ndarray], lag: int) -> float:
    return float(sum(one[lag] for one in there))


def said_by_bands(pieces: list[Piece], there: list[np.ndarray], lag: int) -> np.ndarray:
    sure = [
        1 - np.exp(np.log(1 - SELDOM) - max(float(one[lag]), np.log(1 - SELDOM)))
        for one in there
    ]
    total = sum(
        (
            share * piece.alike / piece.chance
            for share, piece in zip(sure, pieces, strict=False)
        )
    )
    near = np.arange(max(0, lag - NEAR), min(len(STEPS), lag + NEAR + 1))
    top = near[np.abs(irfft(total, LONG)[STEPS[near]]).argmax()]
    turned = (total * np.exp(2j * np.pi * TONES * STEPS[top] / lf.RATE)).astype(
        np.complex128
    )
    along, size = (
        np.add.reduceat(turned.real, BANDS[:-1]),
        np.add.reduceat(np.abs(turned) ** 2, BANDS[:-1]),
    )
    return np.sign(turned.real.sum()) * along / np.sqrt(size / 2 + 1e-20)


def said_of(pieces: list[Piece], there: list[np.ndarray], lag: int) -> float:
    agreed = float(
        np.clip(said_by_bands(pieces, there, lag), LEAST_SAID, MOST_SAID).sum()
    )
    return float(
        np.sqrt(max(sum(min(float(one[lag]), MOST_IN_A_PLACE) for one in there), 0))
    ) * max(agreed, 0)


def most_said(pieces: list[Piece], there: list[np.ndarray]) -> float:
    whole, wide = (sum(there), round(LOOK_S * lf.RATE))
    return max(
        said_of(pieces, there, begin + int(whole[begin : begin + wide].argmax()))
        for begin in range(0, len(whole), wide)
    )


def direct_of(pieces: list[Piece], there: list[np.ndarray], lag: int) -> float:
    total, told = (summed(pieces, there, lag, FINER), sum(there))
    sure = [
        1 - np.exp(np.log(1 - SELDOM) - max(float(one[lag]), np.log(1 - SELDOM)))
        for one in there
    ]
    own = np.abs(
        irfft(
            sum(
                (
                    share * piece.own / piece.chance
                    for share, piece in zip(sure, pieces, strict=False)
                )
            ),
            FINER * LONG,
        )
    )
    lags = np.arange(len(total)) // FINER
    top = int(np.where(np.abs(lags - lag) <= NEAR, total, 0).argmax())
    by_itself = (
        maximum_filter1d(own, 2 * FINER * NEAR + 1)[np.abs(np.arange(len(total)) - top)]
        / own[0]
        * total[top]
    )
    heard = np.where(
        (told[lags] >= STRONG * told[lag]) & (np.arange(len(total)) <= top),
        total - by_itself,
        0,
    )
    early = np.flatnonzero(heard[1:-1] >= STRONG * total[top])
    if len(early):
        first = 1 + int(early[0])
        top = first + int(
            total[first : first + round(0.001 * FINER * lf.RATE)].argmax()
        )
    before, middle, after = total[top - 1 : top + 2]
    bend = before - 2 * middle + after
    return (
        float(
            STEPS[0] * FINER + top + (0.5 * (before - after) / bend if bend < 0 else 0)
        )
        / FINER
        / lf.RATE
    )


def takes_in(
    path: list[int], pieces: list[Piece], there: list[np.ndarray]
) -> list[tuple[int, int, int]]:
    takes = []
    for at, lag in enumerate(path):
        if takes and takes[-1][2] == lag:
            takes[-1] = (takes[-1][0], at + 1, lag)
        else:
            takes.append((at, at + 1, lag))

    def told(first, last, lag):
        return float(sum(one[lag] for one in there[first:last]))

    kept = []
    for first, last, lag in takes:
        if kept:
            begin, _, ago = kept[-1]
            here, past = (
                summed(pieces[first:last], there[first:last], lag),
                summed(pieces[begin:first], there[begin:first], ago),
            )
            if (
                told(first, last, lag) < WITNESSES
                or told(*kept[-1]) < WITNESSES
                or here[ago] > STRONG * here[lag]
                or (past[lag] > STRONG * past[ago])
            ):
                kept[-1] = (
                    begin,
                    last,
                    max(ago, lag, key=lambda one: told(begin, last, one)),
                )
                continue
        kept.append((first, last, lag))
    return kept


def among_known(
    path: list[int], takes: list[tuple[int, int, int]], there: list[np.ndarray]
) -> list[int]:
    lags = sorted({lag for _, _, lag in takes})
    if len(lags) < 2:
        return path
    return [lags[at] for at in path_of([one[lags] for one in there], BACK)]


def runs_of(path: list[int]) -> list[tuple[int, int, int]]:
    edges = [
        0,
        *(at for at in range(1, len(path)) if path[at] != path[at - 1]),
        len(path),
    ]
    return [(first, last, path[first]) for first, last in itertools.pairwise(edges)]


def in_doubt(path: list[int], there: list[np.ndarray]) -> list[tuple[int, int]]:
    other, doubts = (path_of(there, DOUBT), [])
    for first, last, lag in runs_of(
        [
            lag if abs(lag - ours) > BESIDE // 2 else -1
            for lag, ours in zip(other, path, strict=False)
        ]
    ):
        ours = path[first]
        same = [
            one
            for at, one in enumerate(there)
            if path[at] == ours and (not first <= at < last)
        ]
        if (
            lag >= 0
            and told_by(there[first:last], lag)
            > told_by(there[first:last], ours) + 2 * DOUBT
            and (told_by(same, lag) < 2 * DOUBT)
        ):
            doubts.append((first, last))
    return doubts


def delays_of(voice: lf.Voice, source: np.ndarray) -> Delays:
    pieces = pieces_of(voice, source)
    if not pieces:
        return Delays((), (), 0.0)
    there = [stands_there(piece.height()) for piece in pieces]
    path = path_of(there)
    closer = [
        np.where(
            np.abs(np.arange(len(STEPS)) - path[at]) <= BESIDE // 2,
            stands_there(piece.height(), NEAR),
            0,
        )
        for at, piece in enumerate(pieces)
    ]
    path = path_of(closer)
    takes = takes_in(path, pieces, closer)
    narrow = [stands_there(piece.height(), NEAR) for piece in pieces]
    path = among_known(
        [lag for first, last, lag in takes for _ in range(first, last)], takes, narrow
    )
    lates = {
        lag: direct_of(
            *zip(
                *[
                    (piece, one)
                    for piece, one, at in zip(pieces, narrow, path, strict=False)
                    if at == lag
                ],
                strict=False,
            ),
            lag,
        )
        for lag in set(path)
    }
    found = []
    for first, last, lag in runs_of(path):
        if found and abs(lates[lag] - lates[found[-1][2]]) < SAME_S:
            before = found[-1]
            found[-1] = (
                before[0],
                last,
                max(
                    (lag, before[2]),
                    key=lambda one: told_by(narrow[before[0] : last], one),
                ),
            )
        else:
            found.append((first, last, lag))
    seams, unsure = (
        [0.0],
        [
            (pieces[first].begin_s, pieces[last - 1].end_s)
            for first, last in in_doubt(
                [lag for first, last, lag in found for _ in range(first, last)], narrow
            )
        ],
    )
    for before, after in itertools.pairwise(found):
        seam, begin, end = seam_between(
            voice.wave,
            source,
            pieces[before[1] - 1].begin_s,
            pieces[after[0]].end_s,
            (int(STEPS[before[2]]), int(STEPS[after[2]])),
        )
        seams.append(seam)
        if abs(lates[before[2]] - lates[after[2]]) > HEAD_S:
            unsure.append((begin, end))
    seams.append(len(voice.wave) / lf.RATE)
    return Delays(
        tuple(
            (
                (float(begin), float(end), lates[one[2]])
                for begin, end, one in zip(seams, seams[1:], found, strict=False)
            )
        ),
        tuple(sorted(((float(begin), float(end)) for begin, end in unsure))),
        most_said(pieces, narrow),
    )


def moved_finely(wave: np.ndarray, by_s: float, length: int) -> np.ndarray:
    room = next_fast_len(max(len(wave), length) + round(lf.RATE * 0.5), real=True)
    turned = rfft(wave, room) * np.exp(
        -2j * np.pi * by_s * rfftfreq(room, 1 / lf.RATE)
    ).astype(np.complex64)
    return irfft(turned, room)[:length].astype(np.float32)


def as_heard(
    wave: np.ndarray, takes: tuple[tuple[float, float, float], ...], length: int
) -> np.ndarray:
    if len(takes) == 1:
        return moved_finely(wave, takes[0][2] - AHEAD_S, length)
    seams, at, whole = (
        [take[0] for take in takes[1:]],
        np.arange(length) / lf.RATE,
        np.zeros(length, np.float32),
    )
    for number, (_, _, late) in enumerate(takes):
        share = np.ones(length, np.float32)
        if number:
            share *= np.clip((at - seams[number - 1]) / SEAM_S + 0.5, 0, 1).astype(
                np.float32
            )
        if number < len(seams):
            share *= np.clip((seams[number] - at) / SEAM_S + 0.5, 0, 1).astype(
                np.float32
            )
        whole += share * moved_finely(wave, late - AHEAD_S, length)
    return whole
