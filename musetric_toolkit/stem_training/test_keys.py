from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.examples import turned
from musetric_toolkit.stem_training.keys import TURNS, best_of, fits, pitch_classes

RATE = 44100
MAJOR = (0, 4, 7, 12, 16, 19)


def chord(
    root: float, notes: tuple[int, ...] = MAJOR, seconds: float = 6.0
) -> torch.Tensor:
    time = torch.arange(int(seconds * RATE)) / RATE
    return (
        sum(
            torch.sin(2 * torch.pi * root * 2 ** (note / 12) * time) for note in notes
        ).expand(2, -1)
        * 0.1
    )


class Keys(unittest.TestCase):

    def test_a_chord_is_known_by_its_notes(self) -> None:
        held = pitch_classes(chord(261.63), RATE)
        self.assertEqual(
            sorted(held.topk(3).indices.tolist()),
            sorted((note + 3) % 12 for note in (0, 4, 7)),
        )
        self.assertLess(abs(float(held.norm()) - 1), 1e-05)

    def test_the_best_turn_brings_another_key_home(self) -> None:
        own = pitch_classes(chord(261.63), RATE)
        others = torch.stack(
            [
                pitch_classes(chord(261.63 * 2 ** (step / 12)), RATE)
                for step in (2, 6, -1)
            ]
        )
        near = best_of(own, others, [0, 1, 2], 2)
        self.assertEqual(
            sorted(((at, turn) for at, turn, _ in near)), [(0, -2), (2, 1)]
        )
        self.assertGreater(near[0][2], 0.99)
        self.assertEqual(best_of(own, others, [1], 5)[0][0], 1)
        self.assertEqual(fits(own, others).shape, (3, len(TURNS)))

    def test_noise_has_no_key(self) -> None:
        chance = torch.Generator().manual_seed(0)
        others = [
            pitch_classes(torch.randn(2, 20 * RATE, generator=chance), RATE)
            for _ in range(6)
        ]
        alike = [
            abs(float(one @ other))
            for i, one in enumerate(others)
            for other in others[:i]
        ]
        self.assertLess(sum(alike) / len(alike), 0.45)

    def test_turning_a_band_moves_its_notes_by_as_much(self) -> None:
        wave, own = (chord(261.63), pitch_classes(chord(261.63), RATE))
        for turn in TURNS:
            moved = turned(wave, turn)
            self.assertGreater(
                float(pitch_classes(moved, RATE).roll(-turn) @ own), 0.97, turn
            )
            self.assertLess(
                abs(moved.shape[1] / wave.shape[1] * 2 ** (turn / 12) - 1), 0.012
            )
        self.assertIs(turned(wave, 0), wave)


if __name__ == "__main__":
    unittest.main()
