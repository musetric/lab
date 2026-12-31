from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.behind_the_cut import as_one, stretch_that_sings
from musetric_toolkit.stem_training.check_loudness import power_of
from musetric_toolkit.stem_training.song_unet import RATE

SECONDS, LEFT = 12, 0.5


def noise(seed: int, seconds: int, level: float) -> torch.Tensor:
    dice = torch.Generator().manual_seed(seed)
    return level * torch.randn(1, seconds * RATE, generator=dice).expand(2, -1)


class BehindTheCut(unittest.TestCase):
    def setUp(self) -> None:
        at = torch.arange(SECONDS * RATE) / RATE
        self.sings = (at % 4) < 2  # noqa: PLR2004
        tone = sum(
            torch.sin(2 * torch.pi * 220 * part * at) / part for part in range(1, 9)
        )
        self.voice = (0.1 * tone * self.sings).expand(2, -1)
        self.hiss = noise(0, SECONDS, 0.002)

    def one(self, told: torch.Tensor, left: torch.Tensor) -> tuple | None:
        return as_one(self.voice + self.hiss, left, told, power_of(self.voice))

    def test_what_the_cut_left_under_the_singing_goes_and_the_voice_stays(self) -> None:
        left = self.voice + LEFT * self.hiss * self.sings
        kept, against, bare = self.one(power_of(self.hiss), left)
        off, before = ((wave - self.voice)[:, self.sings] for wave in (kept, left))
        self.assertLess(float(off.square().sum() / before.square().sum()), 0.5)
        self.assertLess(float(off.square().sum() / self.voice.square().sum()), 1e-4)
        self.assertGreater(bare, 0.3)
        self.assertLess(max(map(abs, against)), 4)

    def test_a_noise_the_network_makes_up_counts_no_more_than_the_floor(self) -> None:
        left = self.voice + LEFT * self.hiss * self.sings
        told = power_of(self.hiss)
        loud = torch.where(power_of(self.voice).mean(0) > told.mean(), 1e4, 1.0)
        kept, _, _ = self.one(told * loud, left)
        gone = (self.voice - kept)[:, self.sings]
        self.assertLess(float(gone.square().sum() / self.voice.square().sum()), 1e-3)

    def test_without_a_bare_rest_nothing_is_made(self) -> None:
        self.assertIsNone(self.one(power_of(self.hiss), self.voice + LEFT * self.hiss))

    def test_the_stretch_begins_where_as_much_is_sung_as_in_a_song(self) -> None:
        silent, sung = torch.zeros(2, 40 * RATE), noise(1, 60, 0.1)
        begin = stretch_that_sings(torch.cat((silent, sung), 1)) / RATE
        self.assertAlmostEqual(begin, 40 - 0.28 * 60, delta=0.1)
