# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.hum_passages import alike_db, passage
from musetric_toolkit.stem_training.still_lines import RATE


class PassageTests(unittest.TestCase):

    def sung(self, spans: list[tuple[int, int]], seconds: int) -> np.ndarray:
        time = np.arange(seconds * RATE) / RATE
        wave = (
            0.1
            * np.sin(2 * np.pi * 220 * time)
            * sum(((time >= start) & (time < end) for start, end in spans))
        )
        return np.stack([wave] * 2).astype(np.float32)

    def hum(self, seconds: int, silent: tuple[int, int] = (0, 0)) -> np.ndarray:
        time = np.arange(seconds * RATE) / RATE
        return np.stack(
            [
                0.001
                * np.sin(2 * np.pi * 60 * time)
                * ((time < silent[0]) | (time >= silent[1]))
            ]
            * 2
        ).astype(np.float32)

    def test_the_hum_sounds_in_the_pause(self) -> None:
        sung = self.sung([(0, 30), (34, 60), (63, 90)], 90)
        _, _, pause = passage(sung, self.hum(90, (29, 35)))
        self.assertAlmostEqual(pause[0], 60, delta=0.1)

    def test_the_passage_holds_singing_on_both_sides_of_a_pause(self) -> None:
        start, end, pause = passage(self.sung([(0, 30), (34, 60)], 60), self.hum(60))
        self.assertEqual(end - start, 20)
        self.assertTrue(start < 30 and end > 34)
        self.assertAlmostEqual(pause[1] - pause[0], 4, delta=0.1)

    def test_a_long_pause_makes_it_longer(self) -> None:
        start, end, _ = passage(self.sung([(0, 30), (47, 80)], 80), self.hum(80))
        self.assertEqual(end - start, 25)

    def test_what_was_taken_can_be_heard_as_loud_as_the_voice_but_never_clips(
        self,
    ) -> None:
        voice = np.full((2, 1000), 1000, np.int32)
        self.assertEqual(alike_db(voice, voice // 100), 40)
        peaky = np.zeros((2, 1000), np.int32)
        peaky[:, 0] = 16000
        self.assertAlmostEqual(alike_db(voice, peaky), 6, delta=0.1)


if __name__ == "__main__":
    unittest.main()
