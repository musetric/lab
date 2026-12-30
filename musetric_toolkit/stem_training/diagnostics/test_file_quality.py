from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.diagnostics.file_quality import (
    held_at_the_peak,
    sung_heights,
)
from musetric_toolkit.stem_training.song_unet import RATE


class FileQualityTests(unittest.TestCase):
    def test_count_flat_runs_per_channel_including_both_edges(self) -> None:
        audio = np.zeros((48, 2))
        self.assertEqual(held_at_the_peak(audio), 0)
        audio[:3, 0] = 0.2
        audio[-4:, 0] = -0.2
        audio[12:14, 0] = 0.2
        audio[23:32, 1] = 0.9
        self.assertEqual(held_at_the_peak(audio), 2)

    def test_pitch_of_a_sustained_tone(self) -> None:
        wave = np.sin(2 * np.pi * 220 * np.arange(3 * RATE) / RATE)
        summary = sung_heights(wave)
        self.assertGreater(summary["held_s"], 2)
        self.assertAlmostEqual(summary["middle"], 220, delta=2)
        self.assertEqual(sung_heights(wave * 0)["held_s"], 0)
