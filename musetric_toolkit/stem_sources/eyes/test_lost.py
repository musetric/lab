import unittest

import numpy as np

from musetric_toolkit.stem_sources.eyes import lost, near

RATE = near.RATE


def tone(hertz: float, seconds: float, size: float = 0.1) -> np.ndarray:
    return (
        size * np.sin(2 * np.pi * hertz * np.arange(round(seconds * RATE)) / RATE)
    ).astype("float32")


def share(true: np.ndarray, found: np.ndarray) -> np.ndarray:
    level = near.level_of(true, 0, 2, lost.HEIGHT)
    return lost.share_lost(
        level,
        near.level_of(found, 0, 2, lost.HEIGHT),
        lost.top_of(level),
        lost.floor_of(true),
    )


class LostTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sung = np.concatenate([tone(1000, 2), np.zeros(2 * RATE, "float32")])
        self.true = self.sung + np.random.default_rng(3).normal(
            0, 1e-4, 4 * RATE
        ).astype("float32")

    def test_nothing_is_lost_from_the_voice_itself(self) -> None:
        self.assertEqual(share(self.true, self.true).max(), 0)

    def test_a_hole_is_painted_where_it_is(self) -> None:
        found = self.true.copy()
        found[RATE : RATE + RATE // 2] = 0
        columns = share(self.true, found).max(0)
        self.assertEqual(columns[800:1100].min(), 1)
        self.assertEqual(columns[50:700].max(), 0)
        self.assertEqual(columns[1175:1450].max(), 0)

    def test_noise_that_was_taken_away_is_no_loss(self) -> None:
        self.assertLess(share(self.true, self.sung).mean(), 0.001)


if __name__ == "__main__":
    unittest.main()
