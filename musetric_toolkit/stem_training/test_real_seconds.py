from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.real_seconds import RATE, real_seconds


def played(notes: list[int], seed: int = 1) -> torch.Tensor:
    draw, time = (np.random.default_rng(seed), np.arange(RATE) / RATE)
    each = {
        note: sum(
            (
                np.sin(2 * np.pi * hertz * time + turn)
                for hertz, turn in zip(
                    draw.uniform(100, 3500, 9), draw.uniform(0, 6, 9), strict=False
                )
            )
        )
        * np.exp(-3 * time)
        for note in sorted({note for note in notes if note})
    }
    return torch.from_numpy(
        np.concatenate(
            [0.03 * each[note] if note else np.zeros(RATE) for note in notes]
        ).astype(np.float32)
    )[None]


class RealSecondsOf(unittest.TestCase):

    def test_a_loop_counts_once_however_often_it_comes(self):
        found = real_seconds(played([1, 2, 3, 4, 5, 6] * 4))
        self.assertEqual((len(found.copied), found.copied[6]), (18, 0.0))
        self.assertAlmostEqual(found.once_s, found.sounds_s / 4, delta=0.2)

    def test_a_loop_is_known_again_louder_and_a_little_off_its_place(self):
        loop = played([1, 2, 3, 4, 5, 6])
        moved = torch.cat((loop, torch.zeros(1, 1234), 0.4 * loop), 1)
        self.assertGreaterEqual(len(real_seconds(moved).copied), 5)

    def test_a_drum_between_silences_is_known_again(self):
        beat = played([1])
        silent = torch.zeros(1, RATE)
        found = real_seconds(torch.cat([beat, silent, silent, silent] * 6, 1))
        self.assertEqual(sorted(found.copied), [4, 8, 12, 16, 20])

    def test_what_is_played_anew_and_silence_are_no_copies(self):
        found = real_seconds(played([1, 2, 3, 0, 0, 4, 5, 6, 7, 8]))
        self.assertEqual(found.copied, {})
        self.assertEqual(found.once_s, found.sounds_s)
        self.assertLess(found.sounds_s, 8.1)


if __name__ == "__main__":
    unittest.main()
