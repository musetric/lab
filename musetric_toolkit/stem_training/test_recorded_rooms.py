# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import RATE, TAIL, effect, reverb
from musetric_toolkit.stem_training.recorded_rooms import (
    CUT_S,
    echo_of,
    sounding_part,
)

CPU = torch.device("cpu")


def hall(seconds: float, channels: int, seed: int) -> tuple[float, torch.Tensor]:
    time = torch.arange(int(seconds * RATE)) / RATE
    return (
        seconds,
        torch.randn(channels, len(time), generator=torch.Generator().manual_seed(seed))
        * 10 ** (-3 * time / seconds),
    )


def falls_in(echo: torch.Tensor) -> float:
    left = echo.square().sum(0).flip(0).cumsum(0).flip(0)

    def under(db):
        return int(torch.nonzero(left < left[0] * 10 ** (db / 10))[0])

    return 3 * (under(-25) - under(-5)) / RATE


class RecordedRoomTests(unittest.TestCase):

    def setUp(self) -> None:
        self.rooms = [
            ("small", [hall(0.4, 2, 1)]),
            ("middle", [hall(1.2, 1, seed) for seed in (2, 3, 4)]),
            ("large", [hall(2.4, 1, seed) for seed in (5, 6)]),
        ]

    def test_the_direct_sound_and_the_noise_after_the_room_are_cut_off(self) -> None:
        rate, time = (48000, np.arange(48000) / 48000)
        wave = (
            np.random.default_rng(1).normal(size=(2, 48000))
            * (10 ** (-3 * time / 0.4) + 0.003)
            * 0.1
        )
        wave = np.pad(wave, ((0, 0), (240, 0)))
        wave[:, 240] = 5
        sounds = sounding_part(wave, rate)
        self.assertAlmostEqual(sounds[0], 0.005, places=4)
        self.assertTrue(0.2 < sounds[1] - sounds[0] < 0.5)
        echo = echo_of(wave, rate, sounds)
        self.assertEqual(
            float(np.abs(echo[:, : int(CUT_S * RATE) - 20]).max() < 0.05), 1.0
        )
        self.assertLess(float(np.abs(echo).max()), 1)
        self.assertAlmostEqual(echo.shape[1] / RATE, sounds[1] - sounds[0], places=2)

    def test_a_room_lasts_as_long_as_it_is_asked_to(self) -> None:
        for seed in range(12):
            echo, notes = reverb(np.random.default_rng(seed), self.rooms, CPU)
            self.assertEqual(
                notes["seconds"],
                round(np.random.default_rng(seed).uniform(0.3, 2.8), 2),
            )
            self.assertEqual(echo.shape, (2, TAIL))
            self.assertAlmostEqual(float(echo.square().sum()), 1, places=3)
            self.assertLess(
                abs(falls_in(echo) - notes["seconds"]), 0.25 * notes["seconds"] + 0.05
            )
            self.assertLess(
                float(echo[:, : int(0.9 * RATE * notes["pause"])].square().sum()), 0.001
            )

    def test_the_same_draw_gives_the_same_room_and_a_delay_asks_for_none(self) -> None:
        first, again = (
            reverb(np.random.default_rng(3), self.rooms, CPU)[0] for _ in range(2)
        )
        self.assertTrue(torch.equal(first, again))
        kinds = {
            seed: tuple(effect(np.random.default_rng(seed), self.rooms, CPU)[1])
            for seed in range(20)
        }
        seed = next((seed for seed, kind in kinds.items() if kind == ("delay",)))
        self.assertTrue(
            torch.equal(
                effect(np.random.default_rng(seed), self.rooms, CPU)[0],
                effect(np.random.default_rng(seed), [], CPU)[0],
            )
        )


if __name__ == "__main__":
    unittest.main()
