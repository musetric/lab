# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio.editions.steady_cut_576061 import steady_cut
from musetric_toolkit.denoise_audio.rest_floor import rows_a_second

RATE, SIZE, STEP = 44100, 4096, 882


def cells_of(wave: np.ndarray) -> np.ndarray:
    window = np.hanning(SIZE + 1)[:-1]
    padded = np.pad(wave, ((SIZE // 2, SIZE // 2), (0, 0)))
    frames = [
        np.square(
            np.abs(np.fft.rfft(padded[at : at + SIZE] * window[:, None], axis=0))
        ).mean(1)
        for at in range(0, len(wave), STEP)
    ]
    return np.stack(frames, 1) / np.square(window).sum()


def level_db(wave: np.ndarray, first: float, last: float) -> float:
    return float(
        10
        * np.log10(np.square(wave[int(first * RATE) : int(last * RATE)]).mean() + 1e-30)
    )


class ToldNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        at = np.arange(24 * RATE) / RATE
        note = sum(
            0.05 / n * np.sin(2 * np.pi * 220 * n * at) for n in range(1, 13)
        ) * (at % 6 >= 3)
        cls.hiss = 1e-3 * np.random.default_rng(1).normal(size=(24 * RATE, 2))
        cls.audio = note[:, None] + cls.hiss

    def test_the_true_noise_told_from_outside_gives_the_cut_of_the_rests(self) -> None:
        told, _ = steady_cut(
            self.audio, RATE, told_noise=(cells_of(self.hiss), STEP, np.ones(24, bool))
        )
        own, _ = steady_cut(self.audio, RATE)
        for first, last in ((0.5, 2.5), (3.5, 5.5), (9.5, 11.5), (12.5, 14.5)):
            self.assertAlmostEqual(
                level_db(told, first, last), level_db(self.hiss, first, last), delta=1.5
            )
            self.assertAlmostEqual(
                level_db(told, first, last), level_db(own, first, last), delta=0.7
            )

    def test_no_more_is_taken_under_a_note_than_was_told(self) -> None:
        whole, less = (
            steady_cut(
                self.audio,
                RATE,
                told_noise=(cells_of(self.hiss) * share, STEP, np.ones(24, bool)),
            )[0]
            for share in (1, 0.25)
        )
        self.assertLess(level_db(less, 9.5, 11.5), level_db(whole, 9.5, 11.5) - 5)
        self.assertLess(level_db(less, 9.5, 11.5), level_db(self.hiss, 9.5, 11.5) - 6)

    def test_where_it_is_not_known_nothing_is_taken(self) -> None:
        noise, _told = steady_cut(
            self.audio, RATE, told_noise=(cells_of(self.hiss), STEP, np.arange(24) < 12)
        )
        self.assertLess(level_db(noise, 14, 23), -100)
        self.assertGreater(level_db(noise, 1, 10), -65)

    def test_a_second_holds_the_mean_of_its_own_frames(self) -> None:
        cells = np.zeros((2049, 200))
        cells[:, 100:150] = 1.0
        rows, known = rows_a_second(cells, STEP, np.ones(2, bool), 4, RATE)
        np.testing.assert_allclose(
            rows[:, 7].cpu().numpy() * SIZE / 2, [0, 0, 0.5, 0.5], atol=1e-6
        )
        self.assertEqual(known.tolist(), [True] * 4)

    def test_another_grid_or_borders_are_refused(self) -> None:
        for given, borders in (
            (np.ones((1025, 100)), ()),
            (np.ones((2049, 100)), (3.0,)),
        ):
            with self.assertRaises(ValueError):
                steady_cut(
                    self.audio,
                    RATE,
                    told_noise=(given, STEP, np.ones(24, bool)),
                    borders_s=borders,
                )


if __name__ == "__main__":
    unittest.main()
