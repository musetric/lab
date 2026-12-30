from __future__ import annotations

import itertools

import numpy as np

from musetric_toolkit.stem_training.tuning import (
    FINE,
    HOLD_CENTS,
    RAMP_S,
    STEP_S,
    Run,
    cents_of,
    held_part,
    notes_of,
    sung_in,
)

LENT_NOTE_S, WANDERS_AT_MOST = (0.3, 2 * HOLD_CENTS)


def held_notes(run: Run, scale: np.ndarray) -> list[np.ndarray]:
    at, cents = (run.marks / FINE, cents_of(run))
    edges = [0, *np.flatnonzero(np.diff(notes_of(run, cents, scale))) + 1, len(cents)]
    return [
        kept
        for begin, end in itertools.pairwise(edges)
        if (kept := held_part(at, begin, end)) is not None
    ]


def wanderings_of(wave: np.ndarray) -> list[np.ndarray]:
    _, cut, scale = sung_in(wave)
    found = []
    for run in cut if scale is not None else ():
        for kept in held_notes(run, scale) if run.voiced else ():
            at, cents = (run.marks[kept] / FINE, cents_of(run)[kept])
            strays = cents - np.median(cents)
            if at[-1] - at[0] >= LENT_NOTE_S and np.abs(strays).max() < WANDERS_AT_MOST:
                found.append(np.interp(np.arange(at[0], at[-1], STEP_S), at, strays))
    return found


def there_and_back(line: np.ndarray, length: int) -> np.ndarray:
    turn = np.arange(length) % max(2 * len(line) - 2, 1)
    return line[np.minimum(turn, 2 * len(line) - 2 - turn)]


def moved_inside(
    run: Run,
    scale: np.ndarray,
    wanderings: list[np.ndarray] | None,
    draw: np.random.Generator | None,
) -> np.ndarray:
    at, cents, moves = (run.marks / FINE, cents_of(run), np.zeros(len(run.marks)))
    for kept in held_notes(run, scale):
        begin, end = (at[kept[0]], at[kept[-1]])
        near = np.flatnonzero((at >= begin - RAMP_S) & (at <= end + RAMP_S))
        weight = np.clip(
            np.minimum(at[near] - begin, end - at[near]) / RAMP_S + 1, 0, 1
        )
        if wanderings is None:
            wanted = np.median(cents[kept]) - cents[np.clip(near, kept[0], kept[-1])]
        else:
            steps = np.arange(begin - RAMP_S, end + RAMP_S + STEP_S, STEP_S)
            wanted = np.interp(
                at[near],
                steps,
                there_and_back(wanderings[draw.integers(len(wanderings))], len(steps)),
            )
        moves[near] = weight * wanted
    return moves


def held_still(cut: list[Run], scale: np.ndarray) -> list[np.ndarray]:
    return [
        moved_inside(run, scale, None, None) if run.voiced else np.zeros(1)
        for run in cut
    ]


def laid_on(
    cut: list[Run],
    scale: np.ndarray,
    wanderings: list[np.ndarray],
    draw: np.random.Generator,
) -> list[np.ndarray]:
    return [
        moved_inside(run, scale, wanderings, draw) if run.voiced else np.zeros(1)
        for run in cut
    ]
