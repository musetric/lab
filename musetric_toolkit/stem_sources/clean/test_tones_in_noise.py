# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio.straight import as_sung, evened
from musetric_toolkit.stem_sources.clean.no_band_worse import bands_worse, put_in_db
from musetric_toolkit.stem_sources.clean.tones_in_noise import (
    power_by,
    tones_over_the_noise,
)

RATE = 44100
AT = np.arange(8 * RATE) / RATE


def hiss(level: float, seed: int) -> np.ndarray:
    return level * np.random.default_rng(seed).normal(size=(len(AT), 1))


def voice(glide: float) -> np.ndarray:
    pitch = 220 * 2 ** (glide * np.sin(2 * np.pi * 0.7 * AT) / 12)
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    return sum(0.1 / step * np.sin(step * phase) for step in range(1, 13))[:, None]


def lows(level: float) -> np.ndarray:
    spectrum, hertz = np.fft.rfft(
        np.random.default_rng(9).normal(size=len(AT))
    ), np.fft.rfftfreq(len(AT), 1 / RATE)
    return (
        level * np.fft.irfft(spectrum * ((hertz > 22) & (hertz < 38)), len(AT))[:, None]
    )


class TonesInNoise(unittest.TestCase):
    def test_noise_alone_passes(self) -> None:
        told = tones_over_the_noise(
            hiss(1e-3, 1) * 0.98, voice(0) + hiss(1e-3, 1), RATE
        )
        self.assertLess(told["worst_db"], 1.5)

    def test_a_tone_at_the_level_of_the_noise_fails(self) -> None:
        tone = np.sin(2 * np.pi * 440 * AT)[:, None]
        cells = (
            power_by(hiss(1e-3, 1), 4096)[:, 41].mean()
            / power_by(tone, 4096)[:, 41].mean()
        )
        told = tones_over_the_noise(
            hiss(1e-3, 1) + tone * np.sqrt(cells), voice(0) + hiss(1e-3, 1), RATE
        )
        self.assertFalse(told["passes"])
        self.assertGreater(told["over_db"][4096][2], 1.5)


class Straight(unittest.TestCase):
    def test_a_gliding_voice_stands_still_and_comes_back(self) -> None:
        sung = voice(1.0)
        even, way, _ = evened(sung, RATE)

        def middle(wave):
            return np.abs(
                np.fft.rfft(wave[3 * RATE : 5 * RATE, 0] * np.hanning(2 * RATE))
            )

        def widest(wave):
            return int(
                (middle(wave)[4000:5000] > 0.5 * middle(wave)[4000:5000].max()).sum()
            )

        self.assertLess(widest(even), widest(sung) / 4)
        back = as_sung(even, way)[: len(sung)]
        inside = slice(RATE, 7 * RATE)
        self.assertLess(
            np.square(back - sung)[inside].mean(), 1e-6 * np.square(sung)[inside].mean()
        )


class NoBandWorse(unittest.TestCase):
    def test_rumble_that_comes_back_is_told(self) -> None:
        sings = AT % 4 >= 2
        rumble, noise = lows(0.05), hiss(1e-3, 3)
        heard = voice(0) * sings[:, None] + noise + rumble

        def marks(wanted):
            return wanted[::512]

        worse = bands_worse(
            heard,
            noise + rumble,
            noise + rumble * np.where(sings, 0.5, 1)[:, None],
            marks(sings),
            marks(~sings),
            RATE,
        )
        self.assertTrue(worse)
        self.assertTrue(
            all(
                found["where"] == "singing" and found["from_hz"] < 45 for found in worse
            )
        )
        self.assertEqual(
            bands_worse(
                heard, noise + rumble, noise + rumble, marks(sings), marks(~sings), RATE
            ),
            [],
        )

    def test_a_tone_the_cut_puts_in_is_told(self) -> None:
        noise = hiss(1e-3, 4)
        heard = voice(0) + noise
        alien = 2e-3 * np.sin(2 * np.pi * 1130.0 * AT)[:, None]
        self.assertLess(put_in_db(heard, noise), -70)
        self.assertGreater(put_in_db(heard, noise + alien), -60)


if __name__ == "__main__":
    unittest.main()
