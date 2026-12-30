import unittest

import numpy as np

from musetric_toolkit.stem_review.quiet import RATE, SCALE, quiet_cut


def samples() -> np.ndarray:
    t = np.arange(RATE * 12) / RATE
    tone = np.rint(np.sin(2 * np.pi * 19300 * t) * SCALE * 1.5e-4).astype(np.int32)
    return np.column_stack([tone, tone])


class TestQuietIntervals(unittest.TestCase):
    def test_additive(self) -> None:
        signal = samples()
        result = quiet_cut(signal)
        self.assertEqual(len(result.regions), 1)
        np.testing.assert_array_equal(result.candidate + result.removed, signal)
        np.testing.assert_array_equal(result.removed[: RATE // 2], 0)
        np.testing.assert_array_equal(result.removed[-RATE // 2 :], 0)
        self.assertLess(np.abs(result.candidate[RATE:-RATE]).max(), 100)

    def test_protect_attack_and_surroundings(self) -> None:
        signal = samples()
        attack = np.rint(
            1000 * np.sin(2 * np.pi * 480 * np.arange(RATE) / RATE)
        ).astype(np.int32)
        signal[5 * RATE : 6 * RATE, 0] += attack
        result = quiet_cut(signal)
        self.assertEqual(len(result.regions), 2)
        np.testing.assert_array_equal(result.removed[9 * RATE // 2 : 13 * RATE // 2], 0)

    def test_decline_other_frequencies(self) -> None:
        t = np.arange(RATE * 5) / RATE
        voice = np.rint(900 * np.sin(2 * np.pi * 220 * t)).astype(np.int32)[:, None]
        for wave in (voice, np.zeros_like(voice), samples()[:RATE], samples() * 100):
            self.assertFalse(quiet_cut(wave).regions)

    def test_refuse_float(self) -> None:
        with self.assertRaises(ValueError):
            quiet_cut(np.zeros((RATE, 2)))
