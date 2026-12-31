import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.band_notes import RATE
from musetric_toolkit.stem_sources.clean.loop_return import (
    Loop,
    Still,
    loop_return,
)

SECONDS, START_S, END_S, TURN_S = 9, 2.0, 7.0, 0.8
FADE = RATE // 50


def level(sound: np.ndarray) -> float:
    return float(10 * np.log10(np.square(sound).mean() + 1e-20))


def note(hertz: float, seconds: float, loud: float) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    fade = np.minimum(1, np.minimum(at, seconds - at) * RATE / FADE)
    return loud * fade * np.sin(2 * np.pi * hertz * at)


class TestLoopReturn(unittest.TestCase):
    def setUp(self) -> None:
        self.room = np.random.default_rng(1).normal(0, 1e-5, SECONDS * RATE)
        self.loop = np.zeros(SECONDS * RATE)
        for turn in range(6):
            for step, hertz in enumerate((700, 1900, 1300, 2600)):
                begin = round((START_S + 0.05 + turn * TURN_S + step * 0.2) * RATE)
                sound = note(hertz, 0.15, 1e-3)
                self.loop[begin : begin + len(sound)] += sound
        self.inside = slice(round(2.4 * RATE), round(6.4 * RATE))

    def test_what_returns_is_taken_and_a_single_note_stays(self) -> None:
        begin = round(4.52 * RATE)
        sung = np.zeros(SECONDS * RATE)
        sung[begin : begin + RATE // 5] = note(3300, 0.2, 1e-2)
        heard = np.stack([self.room + self.loop + sung] * 2)
        taken, told = loop_return(heard, Loop(START_S, END_S, TURN_S + 0.01))
        self.assertAlmostEqual(told["turn_s"], TURN_S, delta=0.006)
        left = self.loop - taken[0]
        self.assertLess(level(left[self.inside]), level(self.loop[self.inside]) - 8)
        at = np.arange(RATE // 5) / RATE
        tone = np.exp(-2j * np.pi * 3300 * at)
        there = slice(begin, begin + RATE // 5)
        lost = abs((taken[0, there] * tone).sum()) / abs((sung[there] * tone).sum())
        self.assertLess(lost, 0.1)
        self.assertFalse(taken[:, : round(0.9 * RATE)].any())
        self.assertFalse(taken[:, round(8.1 * RATE) :].any())

    def test_a_still_line_is_taken_only_where_it_is_named(self) -> None:
        line = np.zeros(SECONDS * RATE)
        first = round(1.3 * RATE)
        line[first : first + 7 * RATE // 10] = note(2450, 0.7, 1e-3)
        heard = (self.room + self.loop + line)[None]
        named = Loop(START_S, END_S, TURN_S, still=(Still(1.3, 2.0, (2450,)),))
        without, _ = loop_return(heard, Loop(START_S, END_S, TURN_S))
        taken, _ = loop_return(heard, named)
        core = slice(first + RATE // 5, first + RATE // 2)
        self.assertGreater(level(taken[0, core]), level(without[0, core]) + 3)
        self.assertLess(level((line - taken[0])[core]), level(line[core]) - 6)

    def test_the_loop_needs_sound_around_it(self) -> None:
        with self.assertRaisesRegex(ValueError, "both sides"):
            loop_return(self.room[None], Loop(0.5, 5.0, TURN_S))


if __name__ == "__main__":
    unittest.main()
