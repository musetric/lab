import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.audio_io import pcm_hash, save_results
from musetric_toolkit.denoise_audio.conditioning import borrowed, mute_ranges
from musetric_toolkit.denoise_audio.editions.profiles import STEADY_CUT
from musetric_toolkit.denoise_audio.inference import denoise, samples
from musetric_toolkit.denoise_audio.parameters import RATE, SCALE, settings


class AudioTests(unittest.TestCase):
    def test_resampling_and_integer_pcm(self):
        rate = 48000
        a = np.arange(rate * 4 + 7, dtype=np.int16)
        with patch(
            "musetric_toolkit.denoise_audio.inference.cut_layer",
            side_effect=lambda x, *_: (x * 0.125, {}),
        ):
            result = denoise(a, rate, "floor")
        self.assertEqual(result.estimate.shape, a.shape)
        self.assertEqual(result.details["analysis_rate"], RATE)
        np.testing.assert_array_equal(
            result.remainder + result.estimate, a.astype(float) / 32768
        )
        self.assertGreater(np.max(np.abs(result.estimate)), 0.12)

    def test_parameters(self):
        for rule in (
            {"other": 0},
            {"vocal": 1},
            {"borders_s": [2, 1]},
            {"rests_s": [[0, 0.05]]},
            {"given_s": [[2, 2.5, 90, 50]]},
            {"given_s": [[2, 3]], "untouched_s": [[1, 2.5]]},
            {"named_hz": [float("nan")]},
        ):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                settings("steady", rule, 5, RATE)
        for signal in (
            np.zeros((2, 9)),
            np.array([np.nan]),
            np.zeros(1, dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                samples(signal)

    def test_registered_versions_and_pre_cut(self):
        self.assertIn("333c2886a562", STEADY_CUT)
        signal = np.full((4 * RATE, 2), 0.125)
        with self.assertRaises(ValueError):
            denoise(signal, RATE, parameters={"profile": "unknown"})

        def process(y, rate, **_):
            self.assertEqual(rate, RATE)
            self.assertFalse(y[123:345].any())
            return y / 2, {}

        with patch.dict(STEADY_CUT, {"333c2886a562": process}):
            result = denoise(
                signal,
                RATE,
                parameters={"profile": "333c2886a562", "mute_frames": [[123, 345]]},
            )
        np.testing.assert_array_equal(result.remainder[123:345], 0)
        self.assertEqual(result.remainder[345, 0], 0.0625)
        np.testing.assert_array_equal(signal, 0.125)
        with self.assertRaises(ValueError):
            mute_ranges(signal, [[12, 43], [31, 65]])

    def test_window_gain(self):
        donor = np.ones((RATE, 1))
        rule = {"gain_db": -10, "seconds": [[0, 0.25], [0.75, 1.0]]}
        wave = borrowed(rule, (donor,), RATE)
        self.assertEqual(wave.shape, (RATE // 2, 1))
        np.testing.assert_allclose(wave, 10 ** (-10 / 20))
        with self.assertRaises(ValueError):
            borrowed(rule, (), RATE)

    def test_pcm_grid(self):
        x = np.array([[-1], [0], [1 - 1 / SCALE]])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "layers"
            save_results(target, RATE, {"estimate": x}, {}, flac=True)
            y, rate = sf.read(target / "estimate.flac", always_2d=True)
            self.assertEqual(rate, RATE)
            self.assertEqual(pcm_hash(x), pcm_hash(y))
            with self.assertRaises(ValueError):
                save_results(
                    Path(tmp) / "lossy", RATE, {"estimate": x / 5}, {}, flac=True
                )
            self.assertFalse((Path(tmp) / "lossy").exists())
