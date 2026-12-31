import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import music_in_pauses as pauses


class MusicInPausesTest(unittest.TestCase):
    def setUp(self) -> None:
        draw = np.random.default_rng(1)
        length = pauses.RATE * 60
        self.band = draw.normal(0, 0.1, length)
        self.voice = np.where(
            np.arange(length) < length // 2, draw.normal(0, 0.1, length), 0.0
        )
        self.hiss = draw.normal(0, 0.001, length)

    def test_a_faint_copy_of_the_band_is_found_with_its_level(self) -> None:
        found = pauses.in_pauses(
            self.voice + self.hiss + 0.003 * np.roll(self.band, 1200), self.band
        )
        self.assertAlmostEqual(found["music_db"], -50.5, delta=2.0)
        self.assertGreater(found["share"], 0.05)

    def test_hiss_alone_is_no_music(self) -> None:
        self.assertLess(
            pauses.in_pauses(self.voice + self.hiss, self.band)["share"], 0.015
        )

    def test_silent_pauses_are_not_measured(self) -> None:
        self.assertNotIn("music_db", pauses.in_pauses(self.voice, self.band))

    def test_an_empty_track_gives_nothing(self) -> None:
        self.assertIsNone(pauses.in_pauses(np.zeros(pauses.RATE * 20), self.band))


if __name__ == "__main__":
    unittest.main()
