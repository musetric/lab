# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.laid_noise import noise_of_the_rests, told

RATE, HOP = 44100, 512
AT = np.arange(10 * RATE) / RATE
REST = (np.arange(10 * RATE // HOP + 1) * HOP / RATE < 5).astype(float)


def hiss(seed: int) -> np.ndarray:
    return 1e-3 * np.random.default_rng(seed).normal(size=(len(AT), 1))


def notes() -> np.ndarray:
    return (
        sum(0.1 / step * np.sin(2 * np.pi * 220 * step * AT) for step in range(1, 40))
        * (AT > 5.1)
    )[:, None]


class LaidNoise(unittest.TestCase):
    def test_only_the_rests_are_laid_and_at_their_level(self) -> None:
        laid = noise_of_the_rests(notes() + hiss(1), REST, HOP, RATE)
        self.assertEqual(len(laid), len(AT))
        self.assertLess(np.abs(laid).max(), 8e-3)
        for first in range(10):
            piece = laid[first * RATE : (first + 1) * RATE]
            self.assertAlmostEqual(
                10 * np.log10(np.square(piece).mean()), -60, delta=0.5
            )

    def test_a_true_cut_a_false_one_and_none_are_told_apart(self) -> None:
        clean, laid = notes(), hiss(2)

        def told_of(taken):
            return told(clean, laid, taken, REST, HOP, RATE)

        for row in told_of(laid):
            self.assertEqual((row["level_db"], row["like"]), (0, 1))
            self.assertLess(row["left_wrong_db"], -60)
        for row in told_of(hiss(3)):
            self.assertAlmostEqual(row["left_wrong_db"], 3, delta=1)
            self.assertAlmostEqual(row["like"], 0, delta=0.25)
        for row in told_of(0 * laid):
            self.assertAlmostEqual(row["left_wrong_db"], 0, delta=0.1)
        self.assertGreater(told_of(laid)[1]["playing_over_noise_db"], 40)

    def test_short_rests_do_too(self) -> None:
        short = (np.arange(10 * RATE // HOP + 1) * HOP / RATE % 1 < 0.35).astype(float)
        laid = noise_of_the_rests(
            hiss(4) * np.where(AT % 1 < 0.4, 1, 100)[:, None], short, HOP, RATE
        )
        self.assertAlmostEqual(10 * np.log10(np.square(laid).mean()), -60, delta=0.5)

    def test_a_recording_without_a_rest_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            noise_of_the_rests(notes(), 0 * REST, HOP, RATE)


if __name__ == "__main__":
    unittest.main()
