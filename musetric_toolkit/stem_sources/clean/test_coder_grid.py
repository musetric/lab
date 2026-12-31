# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.coder_grid import (
    FRAME,
    SHAPES,
    coefficients,
    grid_of,
    wall_of,
)

RATE = 48000


def sound(seconds: float) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    turns = 2 * np.pi * np.cumsum(220 * 2 ** (np.sin(2 * np.pi * 5 * at) / 40)) / RATE
    return sum(
        0.1 / step * np.sin(step * turns) for step in range(1, 60)
    ) + 2e-3 * np.random.default_rng(3).normal(size=len(at))


def coded(wave: np.ndarray, offset: int, step: float) -> np.ndarray:
    shape, size = SHAPES["sine"], FRAME
    kept = coefficients(wave, shape, offset)
    kept = np.round(kept / step) * step
    turns = np.cos(
        np.pi
        / size
        * (np.arange(2 * size)[:, None] + 0.5 + size / 2)
        * (np.arange(size) + 0.5)
    )
    out = np.zeros(len(wave))
    for number, row in enumerate(kept):
        first = offset + number * size
        out[first : first + 2 * size] += np.sqrt(2 / size) * shape * (turns @ row)
    return out


class CoderGrid(unittest.TestCase):
    def test_a_coded_sound_shows_its_grid_at_the_right_offset(self) -> None:
        told = grid_of(coded(sound(3), 300, 0.02), RATE)
        self.assertTrue(told["coded"])
        self.assertEqual((told["rate"], told["shape"]), (RATE, "sine"))

    def test_a_sound_that_was_never_coded_shows_none(self) -> None:
        self.assertFalse(grid_of(sound(3), RATE)["coded"])

    def test_a_wall_in_the_highs_is_found(self) -> None:
        wave = np.random.default_rng(4).normal(size=4 * RATE)
        found = np.fft.rfft(wave)
        found[np.fft.rfftfreq(len(wave), 1 / RATE) > 16000] *= 1e-4
        self.assertAlmostEqual(
            wall_of(np.fft.irfft(found, len(wave)), RATE), 16000, delta=600
        )
        self.assertIsNone(wall_of(wave, RATE))


if __name__ == "__main__":
    unittest.main()
