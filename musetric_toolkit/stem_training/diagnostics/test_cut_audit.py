from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.diagnostics import cut_audit as audit
from musetric_toolkit.stem_training.examples import decibels
from musetric_toolkit.stem_training.song_unet import RATE

SECONDS = 20


def sound(seed: int, db: float, start: float = 0, end: float = SECONDS) -> torch.Tensor:
    wave = torch.zeros(2, SECONDS * RATE)
    place = slice(int(start * RATE), int(end * RATE))
    wave[:, place] = torch.randn(
        place.stop - place.start, generator=torch.Generator().manual_seed(seed)
    ) * decibels(db)
    return wave


class CutAuditTest(unittest.TestCase):

    def setUp(self) -> None:
        self.sung, self.noise, self.word = (
            sound(0, -20),
            sound(1, -70),
            sound(2, -50, 8, 9),
        )

    def places(self, found: torch.Tensor, taken: torch.Tensor) -> list[dict]:
        return audit.places_in(audit.measured(found, self.sung, taken))

    def test_a_word_that_went_with_the_noise_is_named(self) -> None:
        rows = self.places(self.sung + self.word, self.noise + self.word)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["from"], 8, delta=0.2)
        self.assertAlmostEqual(rows[0]["to"], 9, delta=0.2)
        self.assertEqual(rows[0]["octaves"][-1], "8000-16000")

    def test_a_judge_that_does_not_hear_it_names_nothing(self) -> None:
        self.assertEqual(self.places(self.sung, self.noise + self.word), [])
        self.assertEqual(
            self.places(self.sung + sound(3, -50, 8, 9), self.noise + self.word), []
        )

    def test_a_steady_noise_that_the_judge_leaves_in_the_voice_is_no_place(
        self,
    ) -> None:
        self.assertEqual(self.places(self.sung + self.noise, self.noise), [])

    def test_what_is_far_under_the_voice_is_not_named(self) -> None:
        faint = sound(2, -85, 8, 9)
        self.assertEqual(self.places(self.sung + faint, sound(1, -110) + faint), [])

    def test_two_words_are_two_places(self) -> None:
        both = self.word + sound(4, -50, 13, 14)
        self.assertEqual(
            [
                round(row["from"])
                for row in self.places(self.sung + both, self.noise + both)
            ],
            [8, 13],
        )
