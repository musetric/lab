# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.joint_table import OPEN_ROOM_READS_DB
from musetric_toolkit.stem_sources.clean.rest_levels import rests_under_loud
from musetric_toolkit.stem_sources.clean.shut_rests import asked, rests_of

RATE = 44100
SONG_S, PHRASE_S, SUNG_S = 40, 4, 2.6


def room(level_db: float, seed: int = 1) -> np.ndarray:
    return (
        10 ** (level_db / 20) * np.random.default_rng(seed).normal(size=SONG_S * RATE)
    ).astype(np.float32)


def singing() -> tuple[np.ndarray, np.ndarray]:
    at = np.arange(SONG_S * RATE) / RATE
    sounds = np.convolve(at % PHRASE_S < SUNG_S, np.hanning(2001) / 1000, "same")
    return (
        sounds * sum(0.1 / n * np.sin(2 * np.pi * 262 * n * at) for n in range(1, 30))
    ).astype(np.float32), sounds > 0.001


class ShutRests(unittest.TestCase):
    def setUp(self) -> None:
        self.voice, self.sounds = singing()

    def test_an_open_room_that_was_taken_leaves_nothing_under_the_lowest_partial(
        self,
    ) -> None:
        told = asked(self.voice + room(-70), room(-70), RATE)
        self.assertTrue(told["can_be_read"])
        self.assertAlmostEqual(told["f0"], 262, delta=6)
        self.assertLess(abs(told["under_over_taken_db"][0]), 2)
        self.assertAlmostEqual(
            told["under_over_rest_db"][0], OPEN_ROOM_READS_DB, delta=1
        )

    def test_a_gate_that_shuts_the_rests_by_20_db_shows_by_20_db(self) -> None:
        shut = np.where(self.sounds, room(-70), 0.1 * room(-70))
        told = asked(self.voice + shut, 0.1 * room(-70, 2), RATE)
        self.assertAlmostEqual(told["under_over_taken_db"][2], 20, delta=1.5)
        self.assertAlmostEqual(
            told["under_over_rest_db"][0] - OPEN_ROOM_READS_DB, 20, delta=1
        )

    def test_a_shut_rest_reads_softer_than_the_room_under_the_singing(self) -> None:
        open_, shut = (
            rests_under_loud(np.stack([self.voice + noise] * 2, 1), RATE)
            for noise in (room(-75), np.where(self.sounds, room(-75), 0.1 * room(-75)))
        )
        for one, other in zip(
            open_["under_loud_db"][1:], shut["under_loud_db"][1:], strict=False
        ):
            self.assertAlmostEqual(other - one, 20, delta=1.5)

    def test_a_silent_file_holds_no_rest(self) -> None:
        self.assertEqual(rests_of(np.zeros(5 * RATE, np.float32), RATE), [])


if __name__ == "__main__":
    unittest.main()
