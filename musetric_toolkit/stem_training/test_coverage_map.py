from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.coverage_map import at_most, named, state
from musetric_toolkit.stem_training.pitch import RATE, sound_of

SECONDS = 6


def tone(hertz: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * np.cumsum(np.broadcast_to(hertz, SECONDS * RATE)) / RATE)


class StateTests(unittest.TestCase):
    def test_a_cell_closes_at_fourteen_players_without_a_fault_or_twenty_two_with_one(
        self,
    ) -> None:
        self.assertEqual(
            [state(13, 0), state(14, 0), state(21, 1), state(22, 1)],
            ["thin", "closed", "thin", "closed"],
        )

    def test_three_tests_without_a_fault_prove_little(self) -> None:
        self.assertAlmostEqual(at_most(3, 0), 1 - 0.05 ** (1 / 3), places=6)

    def test_a_third_at_fault_is_a_hole_and_nothing_tested_is_not_looked_at(
        self,
    ) -> None:
        self.assertEqual(
            [state(3, 1), state(4, 1), state(0, 0), state(1, 1)],
            ["**hole**", "thin", "not looked at", "**hole**"],
        )

    def test_a_hole_is_named_by_the_band_without_which_it_is_none(self) -> None:
        hole, thin = state(3, 1), state(4, 1)
        self.assertEqual(named(hole, {"g18": hole, "f02": hole}), hole)
        self.assertEqual(
            named(hole, {"g18": hole, "f02": thin, "b11": state(0, 0)}),
            "fails over f02 and b11",
        )
        self.assertEqual(named(thin, {"g18": thin, "f02": state(14, 0)}), thin)


class PitchTests(unittest.TestCase):
    def test_a_held_tone_is_one_still_line(self) -> None:
        sound = sound_of(tone(np.array(440.0)))
        self.assertGreater(sound["line"], 0.95)
        self.assertLess(sound["glide"], 0.02)
        self.assertAlmostEqual(sound["height"], 440, delta=20)

    def test_a_tone_that_slides_up_and_down_moves(self) -> None:
        time = np.arange(SECONDS * RATE) / RATE
        self.assertGreater(
            sound_of(tone(300 * 2 ** (np.sin(2 * np.pi * 0.5 * time) / 3)))["glide"],
            0.5,
        )

    def test_noise_and_silence_have_no_line(self) -> None:
        self.assertLess(
            sound_of(np.random.default_rng(0).standard_normal(SECONDS * RATE))["line"],
            0.05,
        )
        self.assertEqual(sound_of(np.zeros(SECONDS * RATE))["line"], 0)
