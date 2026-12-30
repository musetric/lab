# ruff: noqa: PLR2004
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import musetric_toolkit.stem_training.pitch as yin_settings
from musetric_toolkit.stem_training.pitch import QUIET, SUNG, WINDOW, yin

if TYPE_CHECKING:
    from collections.abc import Callable

RATE, FINER = (44100, 4)
FINE = RATE * FINER
STEP_S, SHORTEST_RUN_S = (0.01, 0.06)
UNVOICED_S, SEARCH = (0.01, 0.12)
LOCAL_S, DECIDING_S, HOLD_CENTS, RAMP_S = (0.02, 0.2, 25, 0.05)
SCALE = (0, 2, 4, 5, 7, 9, 11)
LOWEST_HERTZ = 55
ON_NOTE_CENTS = 15
CROSSING_S = 0.004
WAYS = HARD, SOFT, TURNED_ROUND = ("hard", "soft", "turned round")
LIKE_A_VOICE, VOICE_VIBRATO = ("moved like a voice", (5.1, 31))
MOVED_AT_MOST, VIBRATO_HERTZ, VIBRATO_NOTE_S, HELD_S, TOLD_CENTS = (
    200,
    (4, 9),
    0.4,
    0.1,
    5,
)


@dataclass(frozen=True)
class Line:
    at: np.ndarray
    hertz: np.ndarray
    voiced: np.ndarray
    sounds: np.ndarray


@dataclass(frozen=True)
class Run:
    marks: np.ndarray
    voiced: bool


def resampled(wave: np.ndarray, length: int) -> np.ndarray:
    spectrum = np.fft.rfft(wave)
    kept = min(spectrum.shape[-1], length // 2 + 1)
    return np.fft.irfft(spectrum[..., :kept] * (length / wave.shape[-1]), length)


def line_of(wave: np.ndarray) -> Line:
    slow = resampled(wave, len(wave) * yin_settings.RATE // RATE)
    parts = round(yin_settings.HOP / yin_settings.RATE / STEP_S)
    begins = [round(part * yin_settings.HOP / parts) for part in range(parts)]
    told = [yin(slow[begin:]) for begin in begins]
    frames = min(len(part[0]) for part in told)
    pitch, unclear, level = (
        np.stack([part[what][:frames] for part in told], 1).ravel() for what in range(3)
    )
    starts = (np.arange(frames)[:, None] * yin_settings.HOP + np.array(begins)).ravel()
    sounds = level > QUIET * max(level.max(initial=0), 1e-09)
    return Line(
        (starts + (WINDOW + yin_settings.RATE / np.maximum(pitch, 1)) / 2)
        / yin_settings.RATE,
        pitch,
        sounds & (unclear < SUNG),
        sounds,
    )


def stretches(there: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], there.astype(np.int8), [0]))))
    return [(int(begin), int(end)) for begin, end in edges.reshape(-1, 2)]


def marks_in(wave: np.ndarray, begin: int, end: int, periods: np.ndarray) -> np.ndarray:
    first = begin + int(np.abs(wave[begin : begin + int(periods[begin])]).argmax())
    marks = [first]
    while True:
        here = marks[-1]
        period = int(periods[here])
        reach = max(2, int(SEARCH * period))
        if here + period + reach >= end or here + 2 * period + reach >= len(wave):
            return np.array(marks)
        own = wave[max(0, here - period) : here + period]
        later = np.lib.stride_tricks.sliding_window_view(
            wave[max(0, here - period) + period - reach : here + 2 * period + reach],
            len(own),
        )
        alike = later @ own / np.sqrt(np.square(later).sum(1) + 1e-12)
        marks.append(here + period - reach + int(alike.argmax()))


def cut_up(wave: np.ndarray, line: Line) -> list[Run]:
    times = np.arange(len(wave)) / FINE
    held = np.flatnonzero(line.voiced)
    unvoiced = int(UNVOICED_S * FINE)
    if not len(held):
        return [Run(np.arange(0, len(wave), unvoiced), False)]
    periods = FINE / np.interp(times, line.at[held], line.hertz[held])
    cut, at = ([], 0)
    for begin, end in stretches(line.voiced):
        if end - begin < SHORTEST_RUN_S / STEP_S:
            continue
        marks = marks_in(
            wave,
            max(at, int(line.at[begin] * FINE)),
            int(line.at[end - 1] * FINE),
            periods,
        )
        if len(marks) < 4:
            continue
        cut += [Run(np.arange(at, marks[0], unvoiced), False), Run(marks, True)]
        at = int(2 * marks[-1] - marks[-2])
    return [
        run
        for run in (*cut, Run(np.arange(at, len(wave), unvoiced), False))
        if len(run.marks)
    ]


def smooth(values: np.ndarray, at: np.ndarray, seconds: float) -> np.ndarray:
    whole = np.concatenate(([0], np.cumsum(values)))
    begin, end = (
        np.searchsorted(at, at - seconds * FINE / 2),
        np.searchsorted(at, at + seconds * FINE / 2, "right"),
    )
    return (whole[end] - whole[begin]) / (end - begin)


def periods_of(run: Run) -> np.ndarray:
    return np.diff(run.marks, append=2 * run.marks[-1] - run.marks[-2])


def cents_of(run: Run) -> np.ndarray:
    return smooth(
        1200 * np.log2(FINE / periods_of(run) / LOWEST_HERTZ), run.marks, LOCAL_S
    )


def scale_of(cents: np.ndarray, weight: np.ndarray) -> np.ndarray:
    own = (
        np.angle((weight * np.exp(2j * np.pi * cents / 100)).sum()) * 100 / (2 * np.pi)
    )
    held = np.bincount(np.round((cents - own) / 100).astype(int) % 12, weight, 12)
    root = max(
        range(12), key=lambda root: held[[(root + step) % 12 for step in SCALE]].sum()
    )
    return own + np.array(
        sorted(
            100 * (12 * octave + (root + step) % 12)
            for octave in range(6)
            for step in SCALE
        )
    )


def nearest(cents: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return scale[np.abs(cents[:, None] - scale).argmin(1)]


def notes_of(run: Run, cents: np.ndarray, scale: np.ndarray) -> np.ndarray:
    deciding = smooth(cents, run.marks, DECIDING_S)
    notes, held = (nearest(deciding, scale), None)
    for at, wanted in enumerate(notes):
        if held is None or abs(deciding[at] - wanted) + HOLD_CENTS < abs(
            deciding[at] - held
        ):
            held = wanted
        notes[at] = held
    return notes


def shifts(run: Run, scale: np.ndarray, way: str) -> np.ndarray:
    cents = cents_of(run)
    notes = notes_of(run, cents, scale)
    if way in (SOFT, LIKE_A_VOICE):
        moved = np.empty_like(cents)
        edges = [0, *np.flatnonzero(np.diff(notes)) + 1, len(notes)]
        for begin, end in itertools.pairwise(edges):
            moved[begin:end] = notes[begin] - np.median(cents[begin:end])
        hertz, depth = VOICE_VIBRATO
        return smooth(moved, run.marks, RAMP_S) + (
            depth * np.sin(2 * np.pi * hertz * run.marks / FINE)
            if way == LIKE_A_VOICE
            else 0
        )
    return notes - cents if way == HARD else cents - notes


def laid_again(wave: np.ndarray, cut: list[Run], moves: list[np.ndarray]) -> np.ndarray:
    marks = np.concatenate([run.marks for run in cut])
    before, after = (np.diff(marks, prepend=0), np.diff(marks, append=wave.shape[1]))
    padded = np.pad(wave, ((0, 0), (0, int(before.max() + after.max()))))
    out, weight = (np.zeros_like(padded), np.zeros(padded.shape[1]))

    def lay(mark: int, place: int) -> None:
        left, right = (int(before[mark]), int(after[mark]))
        skipped = max(0, left - place)
        window = np.concatenate(
            (
                np.sin(np.pi / 2 * np.arange(left) / max(left, 1)) ** 2,
                np.cos(np.pi / 2 * np.arange(right) / max(right, 1)) ** 2,
            )
        )[skipped:]
        source, target = (marks[mark] - left + skipped, place - left + skipped)
        size = min(len(window), padded.shape[1] - target)
        out[:, target : target + size] += (
            padded[:, source : source + size] * window[:size]
        )
        weight[target : target + size] += window[:size]

    offset = 0
    for run, move in zip(cut, moves, strict=False):
        if not run.voiced or not np.abs(move).max():
            for mark in range(len(run.marks)):
                lay(offset + mark, int(run.marks[mark]))
        else:
            wanted = smooth(periods_of(run).astype(float), run.marks, LOCAL_S) / 2 ** (
                move / 1200
            )
            place = float(run.marks[0])
            while place <= run.marks[-1]:
                mark = int(np.abs(run.marks - place).argmin())
                lay(offset + mark, round(place))
                place += np.interp(place, run.marks, wanted)
        offset += len(run.marks)
    return (out / np.maximum(weight, 1e-09))[:, : wave.shape[1]]


def read_at(wave: np.ndarray, at: np.ndarray) -> np.ndarray:
    at = np.clip(at, 0, wave.shape[1] - 2)
    whole = at.astype(int)
    return wave[:, whole] * (1 - (at - whole)) + wave[:, whole + 1] * (at - whole)


def read_along(wave: np.ndarray, cut: list[Run], moves: list[np.ndarray]) -> np.ndarray:
    out, crossing = (wave.copy(), int(CROSSING_S * FINE))
    fading = np.arange(crossing) / crossing
    for run, move in zip(cut, moves, strict=False):
        if not run.voiced or not np.abs(move).max():
            continue
        periods, faster = (periods_of(run), 2 ** (move / 1200) - 1)
        at, end, ahead, leaving = (int(run.marks[0]), int(run.marks[-1]), 0.0, None)
        while at < end:
            here = np.arange(at, min(end, at + FINE))
            drift = np.full(len(here), ahead)
            for _ in range(2):
                drift = ahead + np.cumsum(np.interp(here + drift, run.marks, faster))
            period = np.interp(here + drift, run.marks, periods)
            over = np.flatnonzero(
                (np.abs(drift) >= period) & (np.arange(len(here)) >= crossing)
            )
            upto = int(over[0]) + 1 if len(over) else len(here)
            read = read_at(wave, here[:upto] + drift[:upto])
            if leaving is not None:
                size = min(crossing, upto)
                read[:, :size] = read[:, :size] * fading[:size] + read_at(
                    wave, here[:size] + drift[:size] + leaving
                ) * (1 - fading[:size])
            out[:, at : at + upto] = read
            ahead, leaving = (float(drift[upto - 1]), None)
            if len(over):
                leaving = float(np.sign(ahead) * period[upto - 1])
                ahead -= leaving
            at += upto
        size = min(crossing, wave.shape[1] - end)
        out[:, end : end + size] = wave[:, end : end + size] * fading[:size] + read_at(
            wave, np.arange(end, end + size) + ahead
        ) * (1 - fading[:size])
    return out


def sung_in(wave: np.ndarray) -> tuple[np.ndarray, list[Run], np.ndarray | None]:
    fine = resampled(wave, wave.shape[1] * FINER)
    cut = cut_up(fine.mean(0), line_of(wave.mean(0)))
    sung = [run for run in cut if run.voiced]
    if not sung:
        return (fine, cut, None)
    middles = np.concatenate(
        [smooth(cents_of(run), run.marks, DECIDING_S) for run in sung]
    )
    return (
        fine,
        cut,
        scale_of(middles, np.concatenate([periods_of(run) for run in sung])),
    )


def halfway(values: np.ndarray, weight: np.ndarray) -> float:
    order = np.argsort(values)
    return float(
        values[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]
    )


def changes_in(at: np.ndarray, cents: np.ndarray, edges: list[int]) -> list[float]:
    found = []
    for before, edge, after in zip(edges, edges[1:], edges[2:], strict=False):
        left = np.flatnonzero(
            np.abs(cents[before:edge] - np.median(cents[before:edge])) < HOLD_CENTS
        )
        right = np.flatnonzero(
            np.abs(cents[edge:after] - np.median(cents[edge:after])) < HOLD_CENTS
        )
        found.append(
            at[edge + right[0]] - at[before + left[-1]]
            if len(left) and len(right)
            else at[after - 1] - at[before]
        )
    return found


def held_part(at: np.ndarray, begin: int, end: int) -> np.ndarray | None:
    kept = begin + np.flatnonzero(
        (at[begin:end] - at[begin] >= DECIDING_S / 2)
        & (at[end - 1] - at[begin:end] >= DECIDING_S / 2)
    )
    return kept if len(kept) and at[kept[-1]] - at[kept[0]] >= HELD_S else None


def notes_held(wave: np.ndarray) -> list[dict[str, float]]:
    _, cut, scale = sung_in(wave)
    found = []
    for run in cut if scale is not None else ():
        if not run.voiced:
            continue
        at, cents, periods = (run.marks / FINE, cents_of(run), periods_of(run) / FINE)
        edges = [
            0,
            *np.flatnonzero(np.diff(notes_of(run, cents, scale))) + 1,
            len(cents),
        ]
        for begin, end in itertools.pairwise(edges):
            if (kept := held_part(at, begin, end)) is not None:
                middle = float(np.median(cents[kept]))
                found.append(
                    {
                        "at": float(at[kept[0]]),
                        "seconds": float(periods[kept].sum()),
                        "hertz": LOWEST_HERTZ * 2 ** (middle / 1200),
                        "strays": halfway(np.abs(cents[kept] - middle), periods[kept]),
                    }
                )
    return found


def movement(wave: np.ndarray) -> dict[str, float] | None:
    _, cut, scale = sung_in(wave)
    if scale is None:
        return None
    everywhere, held, lasts, changes = ([], [], [], [])
    parts, vibrato, long, hertz = (
        np.zeros(3),
        np.zeros(129),
        0,
        np.fft.rfftfreq(256, STEP_S),
    )
    sides = np.array(
        [
            hertz < VIBRATO_HERTZ[0],
            (hertz >= VIBRATO_HERTZ[0]) & (hertz <= VIBRATO_HERTZ[1]),
            hertz > VIBRATO_HERTZ[1],
        ]
    )
    for run in cut:
        if not run.voiced:
            continue
        at, cents, periods = (run.marks / FINE, cents_of(run), periods_of(run) / FINE)
        edges = [
            0,
            *np.flatnonzero(np.diff(notes_of(run, cents, scale))) + 1,
            len(cents),
        ]
        changes += changes_in(at, cents, edges)
        for begin, end in itertools.pairwise(edges):
            everywhere.append(
                (cents[begin:end] - np.median(cents[begin:end]), periods[begin:end])
            )
            if (kept := held_part(at, begin, end)) is None:
                continue
            strays = cents[kept] - np.median(cents[kept])
            held.append(np.abs(strays))
            lasts.append(periods[kept])
            even = np.arange(at[kept[0]], at[kept[-1]], STEP_S)
            if len(even) * STEP_S >= VIBRATO_NOTE_S:
                for piece in np.array_split(
                    np.interp(
                        even, at[kept], np.clip(strays, -MOVED_AT_MOST, MOVED_AT_MOST)
                    ),
                    int(np.ceil(len(even) / 256)),
                ):
                    power = (
                        2
                        * np.square(np.abs(np.fft.rfft(piece - piece.mean(), 256)))
                        / 256
                    )
                    parts += sides @ power
                    vibrato += np.where(sides[1], power, 0)
                    long += len(piece)
    strays, periods = (
        np.concatenate(values) for values in zip(*everywhere, strict=False)
    )
    slow, depth, tremble = np.sqrt(parts / max(long, 1))
    return {
        "moves": halfway(np.concatenate(held), np.concatenate(lasts)) if held else 0.0,
        "held_s": float(sum(last.sum() for last in lasts)),
        "with_changes": float(
            np.sqrt(
                periods
                @ np.clip(strays, -MOVED_AT_MOST, MOVED_AT_MOST) ** 2
                / periods.sum()
            )
        ),
        "slow": float(slow),
        "vibrato": float(depth),
        "tremble": float(tremble),
        "rate": float(hertz[vibrato.argmax()]) if depth >= TOLD_CENTS else 0.0,
        "change": float(np.median(changes)) if changes else 0.0,
    }


def tuned(
    wave: np.ndarray, ways: tuple[str, ...] = WAYS, moved: Callable = laid_again
) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
    fine, cut, scale = sung_in(wave)
    if scale is None:
        return None
    made = {}
    for way in ways:
        again = resampled(
            moved(
                fine,
                cut,
                [shifts(run, scale, way) if run.voiced else np.zeros(1) for run in cut],
            ),
            wave.shape[1],
        )
        made[way] = again * np.sqrt(np.square(wave).mean() / np.square(again).mean())
    return (made, scale)


def sings_a_line(wave: np.ndarray) -> float:
    line = line_of(wave.mean(0))
    return float(line.voiced.sum() / max(line.sounds.sum(), 1))


def on_notes(wave: np.ndarray, scale: np.ndarray) -> float:
    mono = wave.mean(0)
    sung = [
        run
        for run in cut_up(resampled(mono, len(mono) * FINER), line_of(mono))
        if run.voiced
    ]
    if not sung:
        return 0.0
    cents, periods = (
        np.concatenate([of(run) for run in sung]) for of in (cents_of, periods_of)
    )
    return float(
        periods
        @ (np.abs(cents - nearest(cents, scale)) <= ON_NOTE_CENTS)
        / periods.sum()
    )
