from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.noise_trial import Answer, Trunk, error_of, ideal
from musetric_toolkit.stem_training.song_unet import SongUNet, SongUNetConfig
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog


class NoiseTrial(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(5)
        self.model = SongUNet(
            SongUNetConfig(width=16, heads=2, depth=1, noise=True, voiceless=4)
        ).eval()
        with torch.no_grad():
            self.model.head[-1].weight.normal_(0, 0.05)
        window = self.model.config.window
        self.band, self.noise = (
            torch.randn(2, 2, window) * torch.tensor([1.0, 0.01])[:, None, None],
            torch.randn(2, 2, window) * 0.1,
        )
        self.mix = self.band + self.noise
        self.levels = torch.stack([self.model.song_levels(one) for one in self.mix])

    def test_the_copies_answer_as_the_network_does(self) -> None:
        trunk = Trunk(self.model)
        _, said, before, after = trunk(self.mix, self.levels, torch.zeros(2))
        for free in ("rows", "head", "block"):
            wave = trunk.wave(Answer(self.model, free), self.mix, before, after)
            self.assertLess(
                float((wave - said).abs().max()),
                0.001 * float(said.abs().max()) + 1e-06,
            )

    def test_only_the_rows_learn(self) -> None:
        learns = [p for p in Answer(self.model, "rows").parameters() if p.requires_grad]
        self.assertEqual(len(learns), 2)

    def test_the_truth_is_cheapest(self) -> None:
        for kind in ("today", "cells", "octaves"):
            costs = [
                float(error_of(kind, said, self.mix, self.noise, self.mix, self.mix))
                for said in (
                    self.noise,
                    ideal(self.noise, self.mix),
                    torch.zeros_like(self.mix),
                    self.mix,
                )
            ]
            self.assertLess(costs[0], 0.02)
            self.assertLess(costs[1], costs[2])


if __name__ == "__main__":
    unittest.main()
