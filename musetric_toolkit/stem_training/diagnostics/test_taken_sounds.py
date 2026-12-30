from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.diagnostics.taken_sounds import (
    labels_in,
    lag_of,
    moved,
    of_three,
    told_of,
)


class TakenSoundsTests(unittest.TestCase):

    def setUp(self) -> None:
        self.guitar, self.drums, self.taken_too = np.random.default_rng(1).normal(
            size=(3, 2, 30000)
        )

    def test_the_file_that_the_network_took_stands_first(self) -> None:
        place = {"place": 1, "song": "a", "from": 0.0, "to": 1.0, "strong_db": -9.0}
        row = told_of(
            place,
            0.4 * self.guitar + 0.02 * self.drums,
            self.guitar + self.drums,
            {"drums": self.drums, "guitar": self.guitar},
            {"guitar": "solo"},
        )
        self.assertEqual([one["file"] for one in row["nearest"]], ["guitar", "drums"])
        self.assertEqual(
            [one["named"] for one in row["nearest"]], ["guitar (solo)", "drums"]
        )
        self.assertGreater(row["nearest"][0]["alike"], 0.95)
        self.assertLess(row["nearest"][1]["alike"], 0.1)

    def test_what_the_page_calls_a_file_is_read_wherever_it_stands(self) -> None:
        sources = {
            "uploads": [
                {
                    "label": "stems",
                    "files": [
                        {"path": "a/song_3.flac", "label": "bass"},
                        {"path": "a/mix.mp3"},
                    ],
                }
            ]
        }
        self.assertEqual(
            labels_in([sources, {"other": "words"}]), {"a/song_3.flac": "bass"}
        )

    def test_a_sound_in_two_files_is_found_by_both_together(self) -> None:
        halves = [self.guitar + self.drums, self.guitar - self.drums]
        self.assertAlmostEqual(of_three(self.guitar, halves), 1.0, places=6)
        self.assertLess(of_three(self.taken_too, halves), 0.1)

    def test_files_that_begin_earlier_or_later_than_the_song_are_laid_in_place(
        self,
    ) -> None:
        for lag in (700, -700):
            band = moved(self.guitar, lag, 25000)
            self.assertEqual(lag_of(self.guitar, band), lag)
            self.assertEqual(moved(self.guitar, lag, 40000).shape, (2, 40000))
