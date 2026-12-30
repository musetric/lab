# ruff: noqa: PLR2004
from __future__ import annotations

import itertools
import math
import unittest

import torch

from musetric_toolkit.stem_training.known_noise import (
    EDGES_HZ,
    RATE,
    floor_powers,
    known_noise_error,
    known_share,
    own_floor,
)

LENGTH = 6 * RATE


def hiss(db: float, seed: int, many: int = 1) -> torch.Tensor:
    return torch.randn(
        many, 2, LENGTH, generator=torch.Generator().manual_seed(seed)
    ) * 10 ** (db / 20)


def notes(held: bool) -> torch.Tensor:
    time = torch.arange(LENGTH) / RATE
    wave = sum(
        torch.sin(2 * torch.pi * hertz * time) for hertz in (220.0, 330.0, 880.0)
    )
    sounds = torch.ones(LENGTH) if held else (time % 1.0 < 0.6).float()
    return (wave * sounds * 0.7).expand(1, 2, -1)


def error(said: torch.Tensor, noise: torch.Tensor, song: torch.Tensor) -> float:
    wanted = torch.stack((torch.zeros_like(song), song + noise), 1)
    return float(known_noise_error(said, song, noise, wanted, torch.ones(len(song))))


class KnownNoise(unittest.TestCase):

    def test_the_floor_is_the_hiss_and_not_the_held_notes(self) -> None:
        for held in (True, False):
            floors = 10 * floor_powers(own_floor(notes(held) + hiss(-40, 1)))[0].log10()
            for (low, high), floor in list(
                zip(itertools.pairwise(EDGES_HZ), floors.tolist(), strict=False)
            )[2:]:
                self.assertAlmostEqual(
                    floor, -40 + 10 * math.log10((high - low) / (RATE / 2)), delta=2
                )

    def test_noise_under_the_songs_own_is_not_known(self) -> None:
        song = notes(False) + hiss(-40, 1)
        self.assertGreater(float(known_share(hiss(-25, 2), song)), 0.9)
        self.assertLess(float(known_share(hiss(-45, 2), song)), 0.1)

    def test_nothing_is_asked_that_nobody_can_know(self) -> None:
        song, hidden = (notes(False) + hiss(-40, 1), hiss(-45, 2))
        self.assertLess(error(torch.zeros_like(song), hidden, song), 0.001)
        self.assertLess(error(hiss(-40, 1), torch.zeros_like(song), song), 0.02)

    def test_known_noise_and_held_notes_are_asked(self) -> None:
        song, laid = (notes(True) + hiss(-50, 1), hiss(-25, 2))
        silence, truth = (
            error(torch.zeros_like(song), laid, song),
            error(laid, laid, song),
        )
        self.assertGreater(silence, 0.3)
        self.assertLess(truth, 0.001)
        self.assertGreater(error(notes(True), torch.zeros_like(song), song), 0.002)

    def test_a_loud_wall_is_no_hiss_of_its_own(self) -> None:
        wall = hiss(-3, 3)
        self.assertGreater(error(wall, torch.zeros_like(wall), wall), 0.5)


if __name__ == "__main__":
    unittest.main()
