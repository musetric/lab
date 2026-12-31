# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.eyes import near


def lit(image, first: int, last: int) -> np.ndarray:
    return np.flatnonzero(
        np.asarray(image, dtype=int)[first:last, near.LEFT : near.LEFT + near.WIDTH]
        .sum(2)
        .max(0)
        > 300
    )


class NearTest(unittest.TestCase):
    def test_a_stroke_stands_at_its_time_in_the_picture_and_in_the_wave(self) -> None:
        for seconds in (10.0, 4.0):
            wave = np.zeros(round(seconds * near.RATE), "float32")
            wave[round(3.0 * near.RATE) : round(3.0 * near.RATE) + 40] = 0.5
            image = near.strip(wave, 0.0, 10.0, 200, 75, "a stroke")
            drawn = lit(image, near.HEAD + 5, near.HEAD + 60)
            self.assertLess(abs(np.median(drawn) - 450), 8)
            pixels = np.asarray(image, dtype=int)[
                near.HEAD + 200 + 4 : near.HEAD + 200 + 12,
                near.LEFT : near.LEFT + near.WIDTH,
            ]
            high = np.flatnonzero((pixels == near.GREEN).all(2).any(0))
            self.assertLess(abs(np.median(high) - 450), 3)

    def test_a_tone_stands_at_its_pitch(self) -> None:
        time = np.arange(10 * near.RATE) / near.RATE
        image = near.strip(
            np.sin(2 * np.pi * 1000 * time).astype("float32"),
            0.0,
            10.0,
            200,
            60,
            "a tone",
        )
        column = np.asarray(image, dtype=int)[
            near.HEAD : near.HEAD + 200, near.LEFT + 700
        ].sum(1)
        wanted = 200 * (
            1 - np.log(1000 / near.LOW_HZ) / np.log(near.HIGH_HZ / near.LOW_HZ)
        )
        self.assertLess(abs(int(column.argmax()) - wanted), 5)

    def test_a_click_is_not_lost_between_the_columns(self) -> None:
        wave = (
            np.random.default_rng(1).normal(0, 1e-5, 30 * near.RATE).astype("float32")
        )
        for time in np.arange(1.0, 29.0, 1.37):
            wave[round(time * near.RATE)] = 0.5
        image = near.strip(wave, 0.0, 30.0, 200, 60, "clicks")
        drawn = lit(image, near.HEAD + 5, near.HEAD + 60)
        for time in np.arange(1.0, 29.0, 1.37):
            self.assertLess(np.abs(drawn - time * near.WIDTH / 30).min(), 3)
        self.assertLess(len(drawn), 4 * len(np.arange(1.0, 29.0, 1.37)))

    def test_pages_and_places(self) -> None:
        self.assertEqual(near.pages_of(65.0), [(0.0, 30.0), (30.0, 60.0), (60.0, 65.0)])
        self.assertEqual(near.rows_of(60.0, 65.0), [(60.0, 70.0)])
        self.assertEqual(
            near.asked("e08.dry_lead@17.4-17.5"), ("e08", "dry_lead", (17.4, 17.5))
        )
        self.assertEqual(near.asked("e08.dry_lead"), ("e08", "dry_lead", None))


if __name__ == "__main__":
    unittest.main()
