from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.diagnostics.leading_line import (
    FRAME_S,
    followed,
    moves_in,
    runs,
)
from musetric_toolkit.stem_training.song_unet import RATE

SECONDS = 4


def tone(hertz: float, cents: float = 0) -> np.ndarray:
    at = np.arange(SECONDS * RATE) / RATE
    turns = np.cumsum(hertz * 2 ** (cents * np.sin(2 * np.pi * 5.5 * at) / 1200)) / RATE
    wave = sum(
        np.sin(2 * np.pi * number * turns + number) / number for number in range(1, 11)
    )
    return 0.05 * wave / np.sqrt(np.mean(wave**2))


def led(*parts: np.ndarray) -> tuple[float, dict]:
    told = followed(np.stack([sum(parts)] * 2).astype(np.float32))
    return (
        sum((end - begin for begin, end in runs(told, 0, 0.3))) * FRAME_S / SECONDS,
        told,
    )


class LineTests(unittest.TestCase):

    def test_one_line_is_followed_at_its_pitch_with_its_vibrato(self) -> None:
        for hertz in (110, 220, 440, 880):
            part, told = led(tone(hertz))
            self.assertGreater(part, 0.9)
            self.assertAlmostEqual(
                float(np.median(told["pitch"])), hertz, delta=0.01 * hertz
            )
        still, moved = (
            np.median(moves_in(1200 * np.log2(led(tone(440, cents))[1]["pitch"])))
            for cents in (0, 30)
        )
        self.assertLess(still, 1)
        self.assertGreater(moved, 12)

    def test_noise_and_chords_are_led_by_nobody(self) -> None:
        self.assertEqual(
            led(np.random.default_rng(0).normal(size=SECONDS * RATE) * 0.05)[0], 0
        )
        self.assertEqual(led(*map(tone, (220, 262, 330, 392)))[0], 0)

    def test_a_line_leads_when_it_is_louder_than_all_the_rest_together(self) -> None:
        chord = sum(map(tone, (196, 247, 294))) / 3**0.5
        self.assertLess(led(tone(523, 30) / 2, chord)[0], 0.1)
        part, told = led(tone(523, 30) * 2, chord)
        self.assertGreater(part, 0.9)
        self.assertAlmostEqual(float(np.median(told["pitch"])), 523, delta=5)
