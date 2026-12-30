# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

STEP_DB, LOWEST_DB, CLASSES = (3.0, -48.0, 38)
LOUD_DB, FAINT_DB = (18.0, 30.0)
CHANGES, STANDS, MORE, TOGETHER, SURE_GAIN = (2.5, 4.0, 1.3, 2.0, 1.5)
ROUNDS, LAST_ROUNDS = (4, 3)
BANDS = len(lf.STARTS)
BAND_OF = np.repeat(np.arange(BANDS), np.diff(np.append(lf.STARTS, lf.BINS)))


def local(spectrum: np.ndarray) -> np.ndarray:
    return lf.smoothed(np.abs(spectrum) ** 2, 3, 5)


def class_of(ours: np.ndarray, guess: np.ndarray) -> np.ndarray:
    over = lf.db(local(ours)) - lf.db(np.maximum(local(guess), 1e-18))
    return np.clip(np.floor((over - LOWEST_DB) / STEP_DB), 0, CLASSES - 1).astype(
        np.int32
    )


def tops_of(voice: lf.Voice) -> np.ndarray:
    kept = []
    for begin, end in lf.stretches(voice.count):
        rows = np.flatnonzero(voice.sings[begin:end])
        if len(rows):
            kept.append(
                lf.db(local(lf.spectra(voice.wave, begin, end))[rows[::4]]).astype(
                    np.float32
                )
            )
    level = np.concatenate(kept)
    return np.array(
        [np.percentile(level[:, band == BAND_OF], 95) for band in range(BANDS)]
    )


@dataclass(frozen=True)
class Gated:
    known: lf.Known
    filters: np.ndarray
    apart: np.ndarray
    halves: tuple[np.ndarray, ...]
    opens: np.ndarray
    heard: np.ndarray
    sure: np.ndarray
    gain: np.ndarray

    def through(self, ours: np.ndarray, guess: np.ndarray) -> np.ndarray:
        return self.opens[BAND_OF, class_of(ours, guess)].astype(np.float32)

    def taken(self, ours: np.ndarray, guess: np.ndarray) -> np.ndarray:
        made = guess * self.through(ours, guess) * self.heard[BAND_OF]
        return made * no_more_than(ours, made)

    def better_of(self, other: Gated) -> Gated:
        wins = other.gain > self.gain
        bins, bands = (wins[BAND_OF][:, None], wins[:, None])

        def pick(one, two, where):
            return np.where(where, two, one)

        return Gated(
            self.known,
            pick(self.filters, other.filters, bins),
            pick(self.apart, other.apart, bins),
            tuple(
                (
                    pick(one, two, bins)
                    for one, two in zip(self.halves, other.halves, strict=False)
                )
            ),
            pick(self.opens, other.opens, bands),
            pick(self.heard, other.heard, wins),
            pick(self.sure, other.sure, wins),
            pick(self.gain, other.gain, wins),
        )


@dataclass
class Pass:
    gram: np.ndarray
    cross: np.ndarray
    along: np.ndarray
    size: np.ndarray
    gain: np.ndarray


def no_more_than(ours: np.ndarray, guess: np.ndarray) -> np.ndarray:
    return np.sqrt(np.minimum(local(ours) / np.maximum(local(guess), 1e-20), 1))


def folds_of(voice: lf.Voice) -> np.ndarray:
    return np.arange(voice.count) // lf.CHUNK % lf.FOLDS


def one_pass(
    voice: lf.Voice,
    known: lf.Known,
    before: Gated | None,
    tops: np.ndarray,
    only_loud: bool,
    pool: ThreadPoolExecutor,
) -> Pass:
    folds, size, faint = (
        folds_of(voice),
        known.size,
        10 ** ((tops - FAINT_DB) / 10)[BAND_OF],
    )
    made = Pass(
        np.zeros((lf.FOLDS, lf.BINS, size, size), np.complex64),
        np.zeros((lf.FOLDS, lf.BINS, size), np.complex64),
        np.zeros((lf.FOLDS, BANDS, CLASSES)),
        np.zeros((lf.FOLDS, BANDS, CLASSES)),
        np.zeros((lf.FOLDS, BANDS)),
    )
    for begin, end in lf.stretches(voice.count):
        ours, lines = (lf.spectra(voice.wave, begin, end), known.lines(begin, end))
        alive, fold, level = (
            voice.alive[begin:end],
            folds[begin:end],
            np.maximum(local(ours), lf.FAINTEST),
        )
        groups = [
            (one, rows)
            for one in np.unique(fold)
            if len(rows := np.flatnonzero(alive & (fold == one)))
        ]
        if before is None:
            weight = 1 / level
            opens = (
                (lf.db(level) > (tops - LOUD_DB)[BAND_OF]).astype(np.float32)
                if only_loud
                else np.ones_like(level)
            )
        else:
            guess = np.zeros_like(ours)
            for one, rows in groups:
                guess[rows] = sum(
                    (
                        line[rows] * tap
                        for line, tap in zip(
                            lines,
                            before.apart[one].T.astype(np.complex64),
                            strict=False,
                        )
                    )
                )
            opens = before.through(ours, guess)
            away = before.taken(ours, guess)
            rest = np.maximum(local(ours - away), lf.FAINTEST)
            weight = 1 / rest
            falls = (np.abs(ours) ** 2 - np.abs(ours - away) ** 2) / (level + faint)
            for one, rows in groups:
                made.gain[one] += np.add.reduceat(
                    falls[rows].sum(0, dtype=np.float64), lf.STARTS
                )
            where = (fold[:, None] * BANDS + BAND_OF) * CLASSES + class_of(ours, guess)
            for total, value in (
                (made.along, (ours * guess.conj()).real),
                (made.size, np.abs(guess) ** 2),
            ):
                total += np.bincount(  # noqa: PLW2901
                    where[alive].ravel(), (weight * value)[alive].ravel(), total.size
                ).reshape(total.shape)

        def add(at: int) -> None:
            bins = slice(at, at + lf.PART)
            theirs, mine, heavy, through = (
                np.stack([line[:, bins].T for line in lines], 2),  # noqa: B023
                ours[:, bins].T,  # noqa: B023
                weight[:, bins].T,  # noqa: B023
                opens[:, bins].T,  # noqa: B023
            )
            for one, rows in groups:  # noqa: B023
                here = theirs[:, rows] * through[:, rows, None]
                weighed = (here.conj() * heavy[:, rows, None]).transpose(0, 2, 1)
                made.gram[one, bins] += np.matmul(weighed, here)
                made.cross[one, bins] += np.matmul(weighed, mine[:, rows, None])[..., 0]

        list(pool.map(add, range(0, lf.BINS, lf.PART)))
    return made


def slope_of(along: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total, folds = (np.maximum(size.sum(0), 1e-30), len(along))
    slope = along.sum(0) / total
    error = np.sqrt(((along - size * slope) ** 2).sum(0) * folds / (folds - 1)) / total
    return (slope, np.maximum(error, np.sqrt(TOGETHER / total)))


def rising(slope: np.ndarray, error: np.ndarray) -> np.ndarray:
    blocks: list[list[float]] = []
    for value, weight in zip(slope, 1 / error**2, strict=False):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            last, one = (blocks.pop(), blocks[-1])
            one[0] = (one[0] * one[1] + last[0] * last[1]) / (one[1] + last[1])
            one[1], one[2] = (one[1] + last[1], one[2] + last[2])
    return np.concatenate([np.full(many, value) for value, _, many in blocks])


def opened(
    along: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def above(sums):
        return np.cumsum(sums[..., ::-1], -1)[..., ::-1]

    slope, error = slope_of(above(along), above(size))
    by_class, wide = slope_of(along, size)
    by_class = np.where(by_class > CHANGES * wide, by_class, 0)
    by_class[:, 0] = 0
    scale, sure, opens = (np.zeros(BANDS), np.zeros(BANDS), np.ones((BANDS, CLASSES)))
    for band in range(BANDS):
        certain = slope[band] - CHANGES * error[band]
        top = int(certain.argmax())
        if certain[0] > 0 and certain[top] < MORE * slope[band, 0]:
            top = 0
        if certain[top] <= 0 or slope[band, top] < STANDS * error[band, top]:
            continue
        scale[band], sure[band] = (
            slope[band, top],
            slope[band, top] / error[band, top],
        )
        if top:
            shift = round(20 * np.log10(scale[band]) / STEP_DB)
            opens[band] = np.clip(
                rising(by_class[band], wide[band])[
                    np.clip(np.arange(CLASSES) + shift, 0, CLASSES - 1)
                ]
                / scale[band],
                0,
                1,
            )
    return (scale, sure, opens)


def one_fit(
    voice: lf.Voice,
    known: lf.Known,
    before: Gated | None,
    tops: np.ndarray,
    only_loud: bool,
    rounds: int,
    pool: ThreadPoolExecutor,
) -> Gated:
    best = None
    for turn in range(rounds + 1):
        made = one_pass(voice, known, before, tops, only_loud, pool)
        scale, sure, opens = (
            np.ones(BANDS),
            np.zeros(BANDS),
            np.ones((BANDS, CLASSES)),
        )
        if before is not None:
            sure_gain = (
                made.gain.sum(0) - made.gain.std(0) * np.sqrt(lf.FOLDS) * SURE_GAIN
            )
            before = replace(before, gain=sure_gain * before.heard)
            best = (
                best or replace(before, heard=np.zeros(BANDS), gain=np.zeros(BANDS))
            ).better_of(before)
            if turn == rounds:
                break
            scale, sure, opens = opened(made.along, made.size)
        gram, cross = (
            made.gram.astype(np.complex128),
            made.cross.astype(np.complex128),
        )
        if (
            before is None
            or np.abs(np.log(np.maximum(scale[scale > 0], 1e-09))).max(initial=0) < 0.4
        ):
            whole, apart = (
                lf.fitted(gram.sum(0), cross.sum(0)),
                lf.fitted(gram.sum(0) - gram, cross.sum(0) - cross),
            )
            halves = tuple(
                lf.fitted(gram[half::2].sum(0), cross[half::2].sum(0))
                for half in (0, 1)
            )
        else:
            larger = lf.over_bins(np.where(scale > 0, scale, 1))[:, None]
            whole, apart, halves = (
                before.filters * larger,
                before.apart * larger,
                tuple(half * larger for half in before.halves),
            )
        before = Gated(
            known,
            whole,
            apart,
            halves,
            opens,
            (scale > 0).astype(np.float32),
            sure,
            np.zeros(BANDS),
        )
    return best


def gated_filter(
    voice: lf.Voice, ways: dict[str, lf.Known], pool: ThreadPoolExecutor
) -> Gated:
    tops, best = (tops_of(voice), None)
    for known in ways.values():
        plain, loud = (
            one_fit(voice, known, None, tops, only_loud, ROUNDS, pool)
            for only_loud in (False, True)
        )
        found = plain.better_of(loud)
        if best is None or found.gain.sum() > best.gain.sum():
            best = found
    return one_fit(voice, best.known, best, tops, False, LAST_ROUNDS, pool)


def guessed(lines: list[np.ndarray], filters: np.ndarray) -> np.ndarray:
    return sum(
        (
            line * tap
            for line, tap in zip(lines, filters.T.astype(np.complex64), strict=False)
        )
    )


def taken_by(voice: lf.Voice, found: Gated) -> np.ndarray:
    sound = lf.Sound(len(voice.wave))
    for begin, end in lf.stretches(voice.count):
        ours, guess = (
            lf.spectra(voice.wave, begin, end),
            guessed(found.known.lines(begin, end), found.filters),
        )
        sound.add(found.taken(ours, guess) * voice.alive[begin:end, None], begin)
    return sound.whole(len(voice.wave))


def agreed(voice: lf.Voice, found: Gated) -> lf.Agreed:
    both = apart = ours_all = 0.0
    for begin, end in lf.stretches(voice.count):
        rows = voice.sings[begin:end]
        ours, lines = (
            lf.spectra(voice.wave, begin, end),
            found.known.lines(begin, end),
        )
        guess = guessed(lines, found.filters)
        share = np.where(
            np.abs(guess) > 0,
            np.abs(found.taken(ours, guess)) / np.maximum(np.abs(guess), 1e-20),
            0,
        )[rows]
        one, two = (guessed(lines, half)[rows] * share for half in found.halves)
        ours_all += float((np.abs(ours[rows]) ** 2 * lf.EAR).sum())
        both += float(((one * two.conj()).real * lf.EAR).sum())
        apart += float((np.abs(one - two) ** 2 * lf.EAR).sum()) / 4
    if both <= 0 or not ours_all:
        return lf.Agreed(None, None)
    return lf.Agreed(
        round(float(lf.db(both / ours_all)), 1), round(float(lf.db(apart / both)), 1)
    )
