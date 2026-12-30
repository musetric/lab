# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.still_lines import RATE
from musetric_toolkit.stem_training.still_lines_rule import beside, judged, tuned_onto
from musetric_toolkit.stem_training.still_lines_trial import laid_line

SECONDS = 90


class StillLinesRuleTests(unittest.TestCase):

    def setUp(self) -> None:
        time = np.arange(SECONDS * RATE) / RATE
        height = 220 * 2 ** (np.round(2 * np.sin(2 * np.pi * time / 17)) / 12)
        turned = 2 * np.pi * np.cumsum(height) / RATE
        self.sung = np.stack(
            [
                0.1
                * sum(np.sin(part * turned) / part for part in (1, 2, 3))
                * (np.sin(2 * np.pi * time / 12) > -0.4)
            ]
            * 2
        ).astype(np.float32)

    def test_a_still_hum_may_go_and_the_answer_says_which(self) -> None:
        row = judged(self.sung + laid_line(60, self.sung.shape[1], -60, 1), [60.0])
        self.assertTrue(row["passes"], row)
        self.assertEqual(row["chosen"], [60.0])
        self.assertGreater(row["soft_s"], 1)

    def test_a_hum_that_wanders_stays(self) -> None:
        time = np.arange(self.sung.shape[1]) / RATE
        hum = 0.0014 * np.sin(
            2 * np.pi * 60 * time + 3 * np.sin(2 * np.pi * 0.7 * time)
        )
        row = judged(self.sung + hum.astype(np.float32), [60.0])
        self.assertFalse(row["passes"], row)
        self.assertEqual(row["why"], ["the hum falls by less than 10 dB"])

    def test_the_places_beside_keep_off_the_other_lines(self) -> None:
        self.assertEqual(beside(120.0, [120.0, 127.0]), [113.0, 111.0])

    def test_a_note_is_moved_onto_the_line(self) -> None:
        piece = self.sung[:, : 2 * RATE]
        moved = tuned_onto(piece, 240.0)
        power = np.abs(np.fft.rfft(moved[0] * np.hanning(moved.shape[1])))
        self.assertAlmostEqual(power.argmax() * RATE / moved.shape[1], 240, delta=1)
        self.assertIsNone(tuned_onto(piece, 60.0))


if __name__ == "__main__":
    unittest.main()
