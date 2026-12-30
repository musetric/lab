from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.diagnostics.pauses import (
    HOP,
    SIZE,
    amid,
    by_heart,
    muted,
    pauses,
    told_of,
)
from musetric_toolkit.stem_training.examples import through_headphones
from musetric_toolkit.stem_training.song_unet import RATE

SECONDS = 24
MUSIC_FLOOR = -60


class PausesTests(unittest.TestCase):

    def setUp(self) -> None:
        draw = np.random.default_rng(3)
        self.band, self.voice = (
            0.05 * draw.standard_normal(SECONDS * RATE),
            0.1 * draw.standard_normal(SECONDS * RATE),
        )
        self.voice[SECONDS * RATE // 2 :] = 0

    def test_only_the_moments_where_the_voice_rests_and_the_band_plays_count(
        self,
    ) -> None:
        self.band[: RATE // 2] = self.band[-3 * RATE :] = 0
        rest, loud = pauses(self.voice, self.band)
        self.assertAlmostEqual(loud, 0.1, delta=0.003)
        self.assertAlmostEqual(rest.sum() * 4096 / RATE, SECONDS / 2 - 3, delta=0.3)

    def test_the_voice_is_silent_in_its_pauses_and_untouched_elsewhere(self) -> None:
        rest, _ = pauses(self.voice, self.band)
        rest[10:14] = True
        gate = muted(len(self.voice), rest)
        for piece in np.flatnonzero(rest):
            self.assertEqual(np.abs(gate[piece * HOP : piece * HOP + SIZE]).max(), 0)
        self.assertEqual(gate[: 10 * HOP - RATE // 50].min(), 1)
        self.assertLess(np.abs(np.diff(gate)).max(), 0.002)
        self.assertEqual(np.flatnonzero(amid(rest))[:2].tolist(), [11, 12])

    def test_a_faint_band_copy_is_distinct_from_unrelated_noise(
        self,
    ) -> None:
        rest, loud = pauses(self.voice, self.band)
        other, part = (
            0.1
            * 10 ** (-40 / 20)
            * np.random.default_rng(4).standard_normal(len(self.voice)),
            10 * np.log10((7000 - 150) / (RATE / 2)),
        )
        for under in (-40, -55, -70):
            copy = 2 * self.band * 10 ** (under / 20)
            alone, beside = (
                told_of(sound, self.band, rest, loud) for sound in (copy, copy + other)
            )
            self.assertAlmostEqual(alone["left"], under + part, delta=0.3)
            self.assertAlmostEqual(alone["music"], under + part, delta=0.3)
            self.assertTrue(alone["left"] <= alone["worst"] < alone["left"] + 0.5)
            self.assertGreaterEqual(beside["left"], -45.5)
            if under > MUSIC_FLOOR:
                self.assertAlmostEqual(beside["music"], under + part, delta=3)
        self.assertLess(told_of(other, self.band, rest, loud)["music"], -60)

    def test_the_copy_of_the_training_is_found_at_the_level_it_was_laid_at(
        self,
    ) -> None:
        self.band = np.convolve(self.band, np.ones(12) / 12, "same")
        rest, loud = pauses(self.voice, self.band)
        for seed in range(3):
            heard = through_headphones(
                torch.tensor(self.voice)[None],
                torch.tensor(self.band)[None],
                np.random.default_rng(seed),
                (-55, -55),
            )[0].numpy()
            told = told_of(heard, self.band, amid(rest), loud)
            self.assertAlmostEqual(told["left"], -55, delta=2.5)
            self.assertAlmostEqual(told["music"], -55, delta=3.5)

    def test_a_share_of_the_pauses_learned_by_heart_shows_and_none_does_not(
        self,
    ) -> None:
        draw = np.random.default_rng(5)
        own, floor = (
            np.concatenate([draw.uniform(-85, -43, 44), np.full(43, -300.0)]),
            draw.normal(-71, 4, 87),
        )
        told = [
            by_heart(
                {
                    str(name): {
                        "own": one,
                        "left": 10
                        * np.log10(10 ** (rest / 10) + share * 10 ** (one / 10)),
                    }
                    for name, (one, rest) in enumerate(zip(own, floor, strict=True))
                }
            )
            for share in (0, 0.05)
        ]
        self.assertLess(abs(told[0][0]), 0.35)
        self.assertLess(abs(told[0][1]), 2.5 * told[0][2])
        self.assertGreater(told[1][0], 0.5)
        self.assertGreater(told[1][1], 2 * told[1][2])
