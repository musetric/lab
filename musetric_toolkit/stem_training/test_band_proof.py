from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.band_proof import (
    APART,
    BOUND,
    CLEAN,
    FOLLOWS,
    LAID,
    NOT_ASKED,
    NOT_KNOWN,
    PASSED,
    as_loud_as,
    beat_of,
    highest_middle,
    in_octaves,
    proof_of,
    word_of,
)
from musetric_toolkit.stem_training.check_loudness import power_of
from musetric_toolkit.stem_training.noise_hand import evened, over_the_noise
from musetric_toolkit.stem_training.own_noise import CELL, OCTAVES, cells_of
from musetric_toolkit.stem_training.song_unet import RATE

SECONDS, OCTAVE = (16, 5)
EACH = {OCTAVE: 1.0}


def hiss(db: float, seed: int) -> torch.Tensor:
    return torch.randn(
        2, SECONDS * RATE, generator=torch.Generator().manual_seed(seed)
    ) * 10 ** (db / 20)


def notes() -> torch.Tensor:
    at = torch.arange(SECONDS * RATE) / RATE
    swell = 10 ** (torch.sin(2 * torch.pi * at / 3.7) * 12 / 20)
    return (
        sum(
            torch.sin(2 * torch.pi * hertz * at + hertz)
            for hertz in range(150, 12000, 450)
        ).expand(2, -1)
        * swell
        * 0.01
    )


class Truth:

    def __init__(
        self,
        noise: torch.Tensor,
        louder: float = 1.0,
        along: float = 0.0,
        deaf: bool = False,
    ) -> None:
        self.power, self.sound, self.louder, self.along, self.deaf, self.music = (
            evened(power_of(noise), 1, 201),
            None,
            louder,
            along,
            deaf,
            notes(),
        )

    def __call__(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        laid = wave - self.first if hasattr(self, "first") else torch.zeros_like(wave)
        self.first = getattr(self, "first", wave)
        power = self.power * self.louder + (
            0 if self.deaf else evened(power_of(laid), 1, 201)
        )
        level = power_of(self.music).sum(0)
        power = power * (level / level.median()) ** self.along
        return (power, over_the_noise(power_of(wave), power))


class Proof(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.noise, cls.strange = (hiss(-60, 1), hiss(-40, 2))

    def why(
        self, second: float = 1.0, apart: dict | None = EACH, **first
    ) -> tuple[str, list[str]]:
        told, taken = proof_of(
            notes() + self.noise,
            [Truth(self.noise, **first), Truth(self.noise, louder=second)],
            self.strange,
            apart,
        )
        self.assertEqual(taken.shape, self.noise.shape)
        self.assertTrue(all(0 <= place <= SECONDS for place in told["places"].values()))
        row = told["octaves"]["1000 Hz"]
        return (row["word"], row["why"])

    def test_the_true_noise_passes_and_each_mistake_is_named_by_its_own_question(self):
        self.assertEqual(self.why(), (PASSED, []))
        self.assertIn(BOUND, self.why(louder=10.0, second=10.0)[1])
        self.assertEqual(self.why(deaf=True), (NOT_KNOWN, [LAID]))
        self.assertIn(FOLLOWS, self.why(along=0.4)[1])
        self.assertEqual(self.why(second=1.6), (NOT_KNOWN, [APART]))

    def test_without_the_distance_of_the_two_runs_nothing_passes(self):
        self.assertEqual(self.why(apart=None), (NOT_KNOWN, [f"{APART}: {NOT_ASKED}"]))

    def test_a_bound_under_the_line_needs_no_network(self):
        row = {
            "bound_under_db": -65.0,
            BOUND: 20.0,
            LAID: [[0.0, 3.0]],
            FOLLOWS: 1.0,
            APART: 9.0,
        }
        self.assertEqual(word_of(row, 1.0), (CLEAN, []))
        self.assertEqual(
            word_of({**row, "bound_under_db": -64.9}, 1.0),
            (NOT_KNOWN, [BOUND, LAID, FOLLOWS, APART]),
        )

    def test_a_noise_in_a_part_of_the_song_decides_against_the_line(self):
        bound = torch.full((OCTAVES, 60 * RATE // CELL), 1e-09)
        bound[:, -12 * RATE // CELL :] = 1e-05
        self.assertAlmostEqual(float(bound.median()), 1e-09)
        self.assertAlmostEqual(float(highest_middle(bound).max()), 1e-05)

    def test_a_beat_is_told_by_its_time(self):
        strokes = torch.zeros(3000)
        strokes[::24] = 10.0
        told = beat_of(strokes)
        self.assertAlmostEqual(told["every_s"] / 0.48 % 1, 0, places=1)
        self.assertGreater(told["alike"], 0.9)
        self.assertLess(
            beat_of(torch.randn(3000, generator=torch.Generator().manual_seed(1)))[
                "alike"
            ],
            0.2,
        )

    def test_the_laid_noise_is_as_loud_as_what_was_told_in_each_octave(self):
        wanted = torch.logspace(-9, -5, OCTAVES)
        got = in_octaves(
            power_of(as_loud_as(self.strange, wanted)), cells_of(self.strange.shape[1])
        ).mean(1)
        self.assertLess(float((10 * torch.log10(got / wanted))[2:9].abs().max()), 0.7)


if __name__ == "__main__":
    unittest.main()
