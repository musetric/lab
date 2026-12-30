# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.still_lines import RATE, lines_of, without_lines
from musetric_toolkit.stem_training.still_lines_trial import laid_line, less

SECONDS = 60


class StillLinesTests(unittest.TestCase):

    def setUp(self) -> None:
        time = np.arange(SECONDS * RATE) / RATE
        glide = (
            2
            * np.pi
            * np.cumsum(180 * 2 ** (0.4 * np.sin(2 * np.pi * time / 5.3)))
            / RATE
        )
        self.sung = np.stack(
            [
                0.1
                * sum(np.sin(part * glide) / part for part in (1, 2, 3))
                * (np.sin(2 * np.pi * time / 7) > -0.5)
            ]
            * 2
        ).astype(np.float32)

    def test_a_line_leaves_under_the_singing_and_the_voice_stays(self) -> None:
        line = laid_line(120, self.sung.shape[1], -65, 1)
        taken, told = without_lines(self.sung + line, [120.2])
        self.assertGreater(less(line, line - taken), 15)
        self.assertAlmostEqual(told[0]["sides"][0]["hz"], 120, delta=0.06)

    def test_without_a_line_next_to_nothing_leaves(self) -> None:
        for hertz in (120, 250):
            taken, _ = without_lines(self.sung, [hertz])
            self.assertGreater(less(self.sung, taken), 45)

    def test_digital_silence_stays_silent(self) -> None:
        voice = self.sung + laid_line(60, self.sung.shape[1], -60, 2)
        voice[:, 20 * RATE : 25 * RATE] = 0
        taken, _ = without_lines(voice, [60])
        self.assertEqual(np.abs(taken[:, 20 * RATE + 1000 : 25 * RATE - 1000]).max(), 0)
        self.assertGreater(np.abs(taken[:, 18 * RATE : 19 * RATE]).max(), 0)

    def test_no_hum_is_laid_into_a_gap_that_is_muted_to_the_last_bit(self) -> None:
        voice = self.sung + laid_line(60, self.sung.shape[1], -60, 2)
        for start in (8, 20, 33):
            voice[:, start * RATE : (start + 5) * RATE] = (
                np.random.default_rng(start).integers(-1, 2, (2, 5 * RATE)) / 32767
            )
        taken, _ = without_lines(voice, [60])
        self.assertLess(np.abs(taken[:, 21 * RATE : 24 * RATE]).max(), 1 / 32767)
        self.assertGreater(np.abs(taken[:, 26 * RATE : 32 * RATE]).max(), 0.0005)

    def test_a_find_brings_its_companions(self) -> None:
        finds = [
            {
                "song": "a",
                "track": "dry_lead",
                "kind": "line",
                "value": {"hz": 60.0, "others": [{"hz": 120.0}]},
            },
            {"song": "a", "track": "dry_lead", "kind": "click", "value": {}},
            {
                "song": "b",
                "track": "dry_lead",
                "kind": "line",
                "value": {"hz": 50.0, "others": []},
            },
        ]
        self.assertEqual(lines_of(finds, "a", "dry_lead"), [60.0, 120.0])


if __name__ == "__main__":
    unittest.main()
