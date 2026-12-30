from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.effect_apart import laid_effect, shares, told_of


class EffectApartTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(1)
        self.lead = torch.randn(2, 4 * 44100) * 0.1
        draw = torch.Generator().manual_seed(2)
        fall = torch.exp(-torch.arange(44100) / 9000)
        self.rooms = [
            (
                "hall",
                [(1.4, torch.randn(1, 44100, generator=draw) * fall) for _ in range(2)],
            ),
            ("cave", [(4.0, torch.randn(2, 44100, generator=draw) * fall)]),
        ]
        self.wet, _ = self.laid(0)

    def laid(self, song: int) -> tuple[torch.Tensor, dict]:
        return laid_effect(self.lead, song, 0, self.rooms)

    def split(self, into_the_effect: float) -> list[float]:
        plain = torch.zeros(5, *self.lead.shape)
        plain[0] = self.lead
        found = plain.clone()
        found[0] += (1 - into_the_effect) * self.wet
        found[1] += into_the_effect * self.wet
        return shares(plain, found, self.wet)

    def test_the_effect_is_as_loud_as_the_lead_and_the_same_every_time(self) -> None:
        self.assertAlmostEqual(
            float(self.wet.square().mean() / self.lead.square().mean()), 1, places=4
        )
        self.assertTrue(torch.equal(self.wet, self.laid(0)[0]))
        self.assertFalse(torch.equal(self.wet, self.laid(1)[0]))

    def test_the_shares_say_where_the_effect_went(self) -> None:
        found = self.split(0.3)
        self.assertAlmostEqual(found[1], 0.3, places=3)
        self.assertAlmostEqual(found[0], 0.7, places=3)

    def test_a_network_that_sends_a_fixed_part_of_all_there_finds_nothing_apart(
        self,
    ) -> None:
        row = {
            "effects": [{"shares": [0.8, 0.2, 0, 0, 0]}],
            "copies": [{"shares": [0.8, 0.2, 0, 0, 0]}],
        }
        self.assertAlmostEqual(told_of(row)["apart"], 0)


if __name__ == "__main__":
    unittest.main()
