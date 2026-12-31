from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from musetric_toolkit.stem_sources.clean import band_notes as notes
from musetric_toolkit.stem_sources.clean.band_notes import RATE, Route

WINDOW, HOP, MARGIN_S = 2048, 256, 1.0
ASKED_HZ, LIKENESS_HZ = (300, 6000), (1500, 3000)
QUARTILE, QUARTILE_OF_NOISE = 25, 0.55
MOST_TURNS, EVERY, ENOUGH = 7, 12, 50
LOUDER = (0.3, 12)
SEARCH_S, STEP_S = 0.03, 0.005
FAINT, NOTHING = 1e-20, 1e-16


@dataclass(frozen=True)
class Still:
    start_s: float
    end_s: float
    hertz: tuple[float, ...]


@dataclass(frozen=True)
class Loop:
    start_s: float
    end_s: float
    turn_s: float
    sure: float = 3
    most: float = 8
    still: tuple[Still, ...] = ()


@dataclass(frozen=True)
class Passage:
    sound: np.ndarray
    seconds: float

    @cached_property
    def spectrum(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return stft(self.sound, RATE, nperseg=WINDOW, noverlap=WINDOW - HOP)

    @cached_property
    def power(self) -> np.ndarray:
        return uniform_filter((np.abs(self.spectrum[2]) ** 2).mean(0), (3, 5))

    @cached_property
    def inside(self) -> np.ndarray:
        at = self.spectrum[1]
        return (at >= MARGIN_S) & (at <= MARGIN_S + self.seconds)

    @cached_property
    def room(self) -> np.ndarray:
        quiet = np.percentile(self.power[:, self.inside], QUARTILE, axis=1)
        return quiet[:, None] / QUARTILE_OF_NOISE

    def rows(self, hertz: tuple[int, int]) -> np.ndarray:
        rows = self.spectrum[0]
        return (rows >= hertz[0]) & (rows <= hertz[1])

    def other_turns(self, turn: float, rows: np.ndarray) -> np.ndarray:
        power = self.power[rows]
        frames, seen_there = power.shape[1], []
        for count in range(-MOST_TURNS, MOST_TURNS + 1):
            if count == 0:
                continue
            source = np.arange(frames) - round(count * turn * RATE / HOP)
            held = (source >= 0) & (source < frames)
            held[held] &= self.inside[source[held]]
            moved = np.full_like(power, np.nan)
            moved[:, held] = power[:, source[held]]
            seen_there.append(moved)
        stack = np.stack(seen_there)
        known = ~np.isnan(stack).all(0)
        middle = np.zeros_like(power)
        middle[known] = np.nanmedian(stack[:, known], 0)
        whole = np.zeros_like(self.power)
        whole[rows] = middle
        return whole

    def likeness(self, turn: float) -> float:
        band = self.rows(LIKENESS_HZ)
        cells = np.ix_(band, self.inside)
        here, there = (
            10 * np.log10(power[cells] + NOTHING).ravel()
            for power in (self.power, self.other_turns(turn, band))
        )
        return float(np.corrcoef(here, there)[0, 1])

    def share(self, turn: float, sure: float, most: float) -> np.ndarray:
        power, middle = self.power, self.other_turns(turn, self.rows(ASKED_HZ))
        proven = (middle > sure * self.room) & self.inside[None]
        ratio, half = power / np.maximum(middle, FAINT), int(turn * RATE / HOP / 2)
        centres, louder = np.flatnonzero(self.inside)[::EVERY], []
        for centre in centres:
            near = slice(max(0, centre - half), centre + half + 1)
            told = ratio[:, near][proven[:, near]]
            enough = len(told) > ENOUGH
            louder.append(np.clip(np.median(told), *LOUDER) if enough else 1)
        level = np.interp(np.arange(power.shape[1]), centres, louder)
        lowered = np.maximum(self.room, power - most * level * middle)
        left = np.where(proven, lowered, power)
        down = 1 - np.sqrt(np.minimum(1, left / np.maximum(power, FAINT)))
        return uniform_filter(down, (3, 3))

    def sounding(self, share: np.ndarray) -> np.ndarray:
        frames = self.sound.shape[1]
        return np.stack(
            [
                istft(channel * share, RATE, nperseg=WINDOW, noverlap=WINDOW - HOP)[1][
                    :frames
                ]
                for channel in self.spectrum[2]
            ]
        )


def still_lines(sound: np.ndarray, begin_s: float, still: tuple[Still, ...]) -> list:
    power, _ = notes.seen(sound, "cpu")
    lines: list[Route] = []
    for place in still:
        ends = [(s - begin_s + MARGIN_S) * RATE for s in (place.start_s, place.end_s)]
        frames = np.arange(*(int(end / notes.HOP) for end in ends))
        for hertz in place.hertz:
            line = round(hertz * notes.WINDOW / RATE)
            line += int(power[line - 1 : line + 2, frames].mean(1).argmax()) - 1
            lines += notes.segments(frames, np.full(len(frames), line))
    return lines


def loop_return(sound: np.ndarray, loop: Loop) -> tuple[np.ndarray, dict]:
    begin = int((loop.start_s - MARGIN_S) * RATE)
    end = int((loop.end_s + MARGIN_S) * RATE)
    if begin < 0 or end > sound.shape[1]:
        raise ValueError("The loop needs a second of sound on both sides")
    passage = Passage(sound[:, begin:end], loop.end_s - loop.start_s)
    tried = np.arange(
        loop.turn_s - SEARCH_S, loop.turn_s + SEARCH_S + STEP_S / 50, STEP_S
    )
    turn = float(max(tried, key=passage.likeness))
    leak = passage.sounding(passage.share(turn, loop.sure, loop.most))
    if loop.still:
        left = passage.sound - leak
        leak = leak + notes.out_of(left, still_lines(left, loop.start_s, loop.still))
    whole = np.zeros_like(sound)
    whole[:, begin:end] = leak
    return whole, dict(turn_s=turn, likeness=passage.likeness(turn))
