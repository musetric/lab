# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio.without_hum import without_hum

RATE, RESTS_S, LEFT_AT_MOST = 48000, 1.3, 0.01


def lines_over_the_floor(wave: np.ndarray) -> float:
    power = 20 * np.log10(
        np.abs(np.fft.rfft(wave * np.hanning(len(wave)), RATE * 8)) + 1e-12
    )
    hertz = np.arange(len(power)) / 8
    over = [
        power[np.abs(hertz - line) < 1.5].max()
        - np.median(power[(np.abs(hertz - line) > 4) & (np.abs(hertz - line) < 20)])
        for line in range(250, 1300, 100)
    ]
    return float(np.median(over))


class WithoutHum(unittest.TestCase):
    def setUp(self):
        at = np.arange(round(2.3 * RATE)) / RATE
        chance = np.random.default_rng(1)
        self.hum = sum(
            2e-3 / order * np.sin(2 * np.pi * 50 * order * at + order)
            for order in range(3, 40)
        )
        self.rest = 1e-4 * chance.normal(size=len(at)) + self.hum
        self.band = sum(
            0.2 / order * np.sin(2 * np.pi * 146.83 * order * at)
            for order in range(1, 12)
        ) + 0.01 * chance.normal(size=len(at))
        self.band[: round(RESTS_S * RATE)] = 0

    def test_the_hum_falls_and_the_band_over_it_stays(self):
        mixed = self.band + self.rest
        cleaned = without_hum(mixed, RATE)
        quiet = slice(0, round((RESTS_S - 0.1) * RATE))
        self.assertLess(
            lines_over_the_floor(cleaned[quiet]), lines_over_the_floor(mixed[quiet]) - 6
        )
        for part in (quiet, slice(round((RESTS_S + 0.1) * RATE), None)):
            left = np.square((mixed - cleaned - self.hum)[part]).mean()
            self.assertLess(left, np.square(self.hum[part]).mean() * LEFT_AT_MOST)

    def test_a_band_without_a_hum_is_left_as_it_is(self):
        taken = np.square(self.band - without_hum(self.band, RATE)).mean()
        self.assertLess(taken, np.square(self.band).mean() * 1e-6)

    def test_a_rate_that_does_not_hold_whole_periods_is_refused(self):
        with self.assertRaises(ValueError):
            without_hum(self.rest, 22051)


if __name__ == "__main__":
    unittest.main()
