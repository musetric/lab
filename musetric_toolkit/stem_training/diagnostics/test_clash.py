from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.diagnostics.clash import a_semitone_off
from musetric_toolkit.stem_training.keys import pitch_classes
from musetric_toolkit.stem_training.song_unet import RATE


def chord(root: float, notes: tuple[int, ...], seconds: float = 8.0) -> torch.Tensor:
    time = torch.arange(int(seconds * RATE)) / RATE
    return (
        sum(
            torch.sin(2 * torch.pi * root * 2 ** (note / 12) * time) for note in notes
        ).expand(2, -1)
        * 0.05
    )


class ClashTests(unittest.TestCase):

    def test_the_less_compatible_shift_preserves_level_and_duration(self) -> None:
        voice, band = (chord(261.63, (0, 7)), chord(261.63, (0, 4, 7, 12)))
        off, turn, fit = a_semitone_off(voice, band)
        self.assertIn(turn, (-1, 1))
        self.assertEqual(off.shape, band.shape)
        self.assertAlmostEqual(
            float(off.square().mean() / band.square().mean()), 1, delta=0.01
        )
        both = [
            float(pitch_classes(band, RATE).roll(step) @ pitch_classes(voice, RATE))
            for step in (-1, 1)
        ]
        self.assertAlmostEqual(fit, min(both), delta=1e-05)
        self.assertLess(
            float(pitch_classes(off, RATE) @ pitch_classes(voice, RATE)), 0.2
        )
        self.assertGreater(
            float(pitch_classes(band, RATE) @ pitch_classes(voice, RATE)), 0.6
        )
