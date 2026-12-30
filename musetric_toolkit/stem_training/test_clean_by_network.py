from __future__ import annotations

import unittest

import numpy as np
import torch

from musetric_toolkit.stem_training.check_loudness import rests
from musetric_toolkit.stem_training.clean_by_network import back_at_rate, noise_in
from musetric_toolkit.stem_training.noise_lesson import quickly_at_rate
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog


class CleanByNetwork(unittest.TestCase):

    def test_there_and_back_at_another_rate_is_the_same_wave(self):
        time = np.arange(3 * 48000 + 17) / 48000
        wave = np.stack(
            [np.sin(2 * np.pi * 1000 * time), np.sin(2 * np.pi * 9000 * time)]
        ) * np.hanning(len(time))
        back = back_at_rate(quickly_at_rate(wave, 48000), 48000, wave.shape[1])
        self.assertEqual(back.shape, wave.shape)
        self.assertLess(float(np.abs(back - wave)[:, 2000:-2000].max()), 0.001)

    def test_the_noise_goes_and_the_tone_stays_at_the_recordings_own_rate(self):
        for rate in (RATE, 48000):
            time = np.arange(12 * rate) / rate
            tone = 0.2 * np.sin(2 * np.pi * 440 * time) * (time % 3 > 1.0)
            noise = 0.002 * np.random.default_rng(2).standard_normal(len(time))
            taken = noise_in((tone + noise)[None], rate, rests, torch.device("cpu"))
            self.assertEqual(taken.shape, (1, len(time)))
            self.assertLess(
                10
                * np.log10(
                    np.square(noise - taken[0]).mean() / np.square(noise).mean()
                ),
                -5.0,
            )
            self.assertLess(np.square(taken).mean(), 1.2 * np.square(noise).mean())


if __name__ == "__main__":
    unittest.main()
