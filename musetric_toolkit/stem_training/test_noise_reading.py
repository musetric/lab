from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.noise_trial import fresh_told, from_the_song, honest
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

WINDOW = 4 * 44100


class NoiseReading(unittest.TestCase):

    def test_notes_taken_are_told_apart_from_the_songs_own_hiss(self) -> None:
        time = torch.arange(2 * WINDOW) / 44100
        notes = (
            torch.sin(2 * torch.pi * 880 * time) + torch.sin(2 * torch.pi * 3520 * time)
        ).expand(2, -1)
        hiss = (
            torch.randn(2, 2 * WINDOW, generator=torch.Generator().manual_seed(3))
            * 0.01
        )
        song = notes + hiss
        took_notes, took_hiss, took_nothing = (
            from_the_song(said, song, WINDOW)
            for said in (notes * 0.1, hiss, torch.zeros_like(song))
        )
        self.assertAlmostEqual(took_notes["music_taken_db"], -20, delta=0.5)
        self.assertLess(took_hiss["music_taken_db"], -45)
        self.assertAlmostEqual(took_hiss["floor_taken_db"], -40, delta=1)
        self.assertLess(took_nothing["floor_taken_db"], -100)

    def test_the_groups_of_fresh_windows(self) -> None:
        rows = [
            {"laid": laid, "known": known, "costs": {"silence": cost}}
            for laid, known, cost in (
                (True, 0.9, 0.3),
                (True, 0.1, 0.1),
                (False, 0.0, 0.0),
            )
        ]
        told = fresh_told(rows)
        self.assertEqual(
            [
                told[name]["windows"]
                for name in ("all asked", "laid", "laid and known", "nothing laid")
            ],
            [3, 2, 1, 1],
        )
        self.assertEqual(told["laid"]["silence"], 0.2)

    def test_an_honest_answer_finds_what_can_be_known_and_no_more(self) -> None:
        draw = torch.Generator().manual_seed(4)
        song, loud, faint = (
            torch.randn(2, WINDOW, generator=draw) * size for size in (0.01, 0.1, 0.005)
        )
        found, share = honest(loud, song)
        self.assertGreater(share, 0.95)
        self.assertLess(
            float((found - loud).square().sum() / loud.square().sum()), 0.05
        )
        found, share = honest(faint, song)
        self.assertLess(share, 0.01)
        self.assertLess(float(found.square().sum()), 0.01 * float(faint.square().sum()))


if __name__ == "__main__":
    unittest.main()
