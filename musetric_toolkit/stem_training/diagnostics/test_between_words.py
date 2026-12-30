from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.diagnostics.between_words import gaps, stands
from musetric_toolkit.stem_training.song_unet import RATE

WORD_SECONDS = 0.7
OPEN_SECONDS = 16


def singing(hiss_db: float, breath_db: float = -200.0) -> torch.Tensor:
    time, draw = (torch.arange(60 * RATE) / RATE, torch.Generator().manual_seed(2))
    word = (time % 1.0 < WORD_SECONDS).float()
    wave = 0.3 * torch.sin(2 * torch.pi * 300 * time) * word
    turn = torch.rand(61, generator=draw)[time.long()]
    noise = torch.randn(2, len(time), generator=draw)
    sounds = (time % 20 < OPEN_SECONDS).float()
    return (wave + noise * 10 ** (hiss_db / 20)) * sounds + noise * 10 ** (
        (breath_db + 30 * turn) / 20
    ) * sounds


class BetweenWords(unittest.TestCase):

    def test_a_gated_hiss_stands(self) -> None:
        found = gaps(singing(-60.0))
        self.assertTrue(stands(found))
        self.assertLess(found["bands"][1]["spread_db"], 2.5)

    def test_breath_of_changing_size_and_a_clean_voice_do_not(self) -> None:
        self.assertFalse(stands(gaps(singing(-200.0, -70.0))))
        self.assertFalse(stands(gaps(singing(-200.0))))

    def test_too_few_gaps_say_nothing(self) -> None:
        self.assertIsNone(gaps(singing(-60.0)[:, : 5 * RATE]))
        self.assertIsNone(gaps(torch.zeros(2, 60 * RATE)))
