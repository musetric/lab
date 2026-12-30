# ruff: noqa: PLR2004
from __future__ import annotations

import numpy as np

import musetric_toolkit.stem_sources.rounds.leak_filter as lf
from musetric_toolkit.stem_sources.locations import STEM_PROJECT

HERE = STEM_PROJECT / "tools" / "sources"
RATE = 44100
LOUDER_S, LOUDER_DB, NOTHING_DBFS = (0.1, 0.5, -90.0)
NEW_DB, NEW_REACH_DB, NEW_SHARE = (3.0, 70.0, 0.001)
FRAMES = 4
MOVED_S, ALIKE, OVER_CHANCE, LEAST_ROWS = (7.3, 0.3, 0.2, 20)


def by_moments(wave: np.ndarray, seconds: float) -> np.ndarray:
    size = round(seconds * RATE / 2)
    count = wave.shape[-1] // size
    half = (
        np.square(wave[..., : count * size].astype(np.float64))
        .reshape(-1, count, size)
        .mean((0, 2))
    )
    return (half[1:] + half[:-1]) / 2


def louder(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    ours, theirs = (by_moments(before, LOUDER_S), by_moments(after, LOUDER_S))
    return np.where(
        theirs > 10 ** (NOTHING_DBFS / 10), lf.db(theirs) - lf.db(ours), 0.0
    )


def most_louder(before: np.ndarray, after: np.ndarray) -> float:
    return round(float(louder(before, after).max(initial=0)), 2)


def new_cells(before: np.ndarray, after: np.ndarray, loud: float) -> float:
    count, least = (
        lf.frame_count(len(before)),
        loud
        * 10 ** (-NEW_REACH_DB / 10)
        * float(np.square(lf.WINDOW).sum())
        * lf.SIZE
        / 2,
    )
    new = every = 0
    for begin, end in lf.stretches(count):
        ours, theirs = (
            lf.smoothed(np.abs(lf.spectra(wave, begin, end)) ** 2, 3, 5)
            for wave in (before, after)
        )
        heard = (theirs > least) | (ours > least)
        new += int(
            (heard & (theirs > least) & (theirs > ours * 10 ** (NEW_DB / 10))).sum()
        )
        every += int(heard.sum())
    return new / max(every, 1)


def in_thirds(wave: np.ndarray, count: int) -> np.ndarray:
    parts = [
        np.add.reduceat(np.abs(lf.spectra(wave, begin, end)) ** 2, lf.STARTS, 1)[
            :, lf.HEARD
        ]
        for begin, end in lf.stretches(count)
    ]
    whole = np.concatenate(parts)
    whole = whole[: len(whole) // FRAMES * FRAMES]
    return whole.reshape(-1, FRAMES, whole.shape[1]).mean(1)


def held_still(one: np.ndarray, two: np.ndarray, still: np.ndarray) -> float:
    a, b, c = (
        float(np.corrcoef(*pair)[0, 1])
        for pair in ((one, two), (one, still), (two, still))
    )
    return (a - b * c) / max(np.sqrt((1 - b * b) * (1 - c * c)), 1e-06)


def frames_inside(shown: np.ndarray) -> np.ndarray:
    count, before = (len(shown) // lf.HOP, lf.SIZE // lf.HOP - 1)
    whole = np.pad(
        shown[: count * lf.HOP].reshape(count, lf.HOP).min(1) > 0.99, (before, 0)
    )
    return np.lib.stride_tricks.sliding_window_view(whole, before + 1).all(1)


def alike(rest: np.ndarray, band: np.ndarray, inside: np.ndarray) -> float | None:
    ours, theirs = (in_thirds(wave, len(inside)) for wave in (rest, band))
    rows = inside[: len(ours) * FRAMES].reshape(-1, FRAMES).all(1)
    if rows.sum() < LEAST_ROWS:
        return None
    shares, weights = ([], [])
    for at in range(ours.shape[1]):
        one, two = (lf.db(level[rows, at] + 1e-20) for level in (ours, theirs))
        if one.std() > 0 and two.std() > 0:
            shares.append(np.corrcoef(one, two)[0, 1])
            weights.append(ours[rows, at].sum())
    return round(float(np.average(shares, weights=weights)), 2) if shares else None


def holds_band(rest: np.ndarray, band: np.ndarray, inside: np.ndarray) -> dict:
    now, moved = (
        alike(rest, band, inside),
        alike(rest, np.roll(band, round(MOVED_S * RATE)), inside),
    )
    return {
        "alike": now,
        "moved": moved,
        "holds": now is not None and now > ALIKE and (now > (moved or 0) + OVER_CHANCE),
    }


def follows(
    taken: np.ndarray, source: np.ndarray, voice: np.ndarray, sings: np.ndarray
) -> dict:
    count = len(sings)
    ours, theirs, his = (in_thirds(wave, count) for wave in (taken, source, voice))
    rows = sings[: len(ours) * FRAMES].reshape(-1, FRAMES).all(1)
    band_with, voice_with, weights = ([], [], [])
    for band in range(ours.shape[1]):
        used = (
            rows
            & (ours[:, band] > ours[rows, band].max(initial=0) * 1e-07)
            & (theirs[:, band] > 0)
            & (his[:, band] > 0)
        )
        if used.sum() < 50:
            continue
        one, two, three = (lf.db(level[used, band]) for level in (ours, theirs, his))
        band_with.append(held_still(one, two, three))
        voice_with.append(held_still(one, three, two))
        weights.append(ours[rows, band].sum())
    if not weights:
        return {"source": None, "voice": None}
    return {
        "source": round(float(np.average(band_with, weights=weights)), 2),
        "voice": round(float(np.average(voice_with, weights=weights)), 2),
    }
