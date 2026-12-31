from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.coverage_probe import HALF, RATE, shares
from musetric_toolkit.stem_training.markers import MEMORY_GIB, enough, memory
from musetric_toolkit.stem_training.solo_probe import (
    Near,
    louder,
    over_db,
    solo_layout,
    together,
)
from musetric_toolkit.stem_training.song_unet import SongUNet, SongUNetConfig


def sung(seconds: list[int], length: int) -> torch.Tensor:
    wave = torch.zeros(2, length * RATE)
    for second in seconds:
        wave[:, second * RATE : (second + 1) * RATE] = 0.1
    return wave


class MemoryTests(unittest.TestCase):
    def test_either_kind_of_memory_being_short_makes_it_wait_and_its_own_part_does_not(
        self,
    ) -> None:
        def told(physical, commit, ours=0):
            return {
                "physical": {"free": physical, "ours": 0},
                "commit": {"free": commit, "ours": ours},
            }

        self.assertEqual(
            [
                enough(told(*sizes))
                for sizes in (
                    (23, 7.7),
                    (7.7, 23),
                    (MEMORY_GIB, MEMORY_GIB),
                    (23, 7, 3.5),
                )
            ],
            [False, False, True, True],
        )

    def test_what_we_reserve_is_seen_as_ours(self) -> None:
        before = memory()["commit"]["ours"]
        held = torch.ones(2**27)
        self.assertAlmostEqual(
            memory()["commit"]["ours"] - before, 4 * len(held) / 2**30, delta=0.1
        )


class FrontTests(unittest.TestCase):
    def test_passages_are_where_both_sing_four_seconds_at_least_and_twelve_at_most(
        self,
    ) -> None:
        lead, second = sung([*range(0, 20), *range(30, 60)], 80), sung(
            [*range(2, 7), *range(17, 33), *range(40, 60)], 80
        )
        self.assertEqual(
            [(begin / RATE, end / RATE) for begin, end in together(lead, second)],
            [(2, 7), (40, 52)],
        )

    def test_only_the_passage_is_made_louder_and_as_much_as_asked(self) -> None:
        lead, second = torch.randn(2, 20 * RATE), 0.2 * torch.randn(2, 20 * RATE)
        here = slice(5 * RATE, 11 * RATE)
        found = louder(
            second,
            10 ** ((6 - over_db(second[:, here], lead[:, here])) / 20),
            here.start,
            here.stop,
        )
        self.assertAlmostEqual(over_db(found[:, here], lead[:, here]), 6, delta=0.05)
        self.assertTrue(
            torch.equal(found[:, : here.start], second[:, : here.start])
            and torch.equal(found[:, here.stop :], second[:, here.stop :])
        )


class NearTests(unittest.TestCase):
    def test_a_place_of_the_song_is_separated_as_in_the_whole_song(self) -> None:
        torch.manual_seed(0)
        network = SongUNet(
            SongUNetConfig(
                width=8, heads=2, depth=1, song_width=16, song_heads=2, song_depth=1
            )
        ).eval()
        torch.nn.init.normal_(network.head[-1].weight, std=0.1)
        song = 0.1 * torch.randn(2, 30 * RATE)
        begin, end = 17 * HALF, 26 * HALF
        with torch.inference_mode():
            whole, near = network.separate(song)[..., begin:end], Near(
                network, begin, end
            ).separate(song)
        self.assertGreater(float(whole[0].abs().max()), 1e-4)
        self.assertLess(float((whole - near).abs().max()), 1e-6)


class ShareTests(unittest.TestCase):
    def setUp(self) -> None:
        draw = torch.Generator().manual_seed(0)
        self.verse, self.solo, self.band = (
            torch.randn(2, 26 * RATE, generator=draw) * 0.1 for _ in range(3)
        )

    def test_a_solo_in_tune_with_the_singer_is_not_counted_as_the_singer(self) -> None:
        solo = self.solo + 0.5 * self.verse
        found = 0.3 * solo + self.band
        self.assertTrue(
            np.allclose(
                shares(found, self.verse, solo, self.band), [0, 0.3, 1], atol=1e-5
            )
        )

    def test_a_solo_is_laid_first_alone_and_then_beside_the_singer(self) -> None:
        voice, played, alone, beside = solo_layout(self.verse, self.solo[:, : 4 * RATE])
        self.assertFalse(voice[:, alone].any())
        self.assertTrue(torch.equal(played[:, alone], played[:, beside]))
        self.assertTrue(
            torch.equal(voice[:, beside], self.verse[:, 12 * RATE : 16 * RATE])
        )
