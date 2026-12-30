import unittest

import numpy as np

from musetric_toolkit.denoise_audio.spill_levels import measure_rests, measure_spill
from musetric_toolkit.denoise_audio.spill_path import RATE


class TestSpillLevels(unittest.TestCase):
    def test_per_second_levels_and_fitted_path(self) -> None:
        band = np.random.default_rng(913).normal(0, 0.03, (4 * RATE, 2))
        recorded = band.mean(1, keepdims=True) * 0.002
        levels = measure_spill(recorded, band, delay_samples=0)
        self.assertEqual(levels.voice.shape, (5, 4))
        self.assertTrue(levels.sung.all() and levels.audible.all())
        np.testing.assert_allclose(
            levels.voice - levels.band, 20 * np.log10(0.002), atol=2e-4
        )
        np.testing.assert_allclose(levels.under, 0, atol=0.6)

    def test_octave_resolution_and_start_of_frame_timing(self) -> None:
        amplitude = 0.2
        tone = round(1200 * 8192 / RATE)
        samples = 2 * RATE + 4000
        wave = amplitude * np.sin(2 * np.pi * tone * np.arange(samples) / 8192)
        audio = np.stack((wave, wave), axis=1)
        levels = measure_spill(audio, np.zeros_like(audio))
        counts = np.bincount(np.arange(0, samples - 8192 + 1, 2048) // RATE)
        self.assertEqual(levels.voice.shape, (5, len(counts)))
        np.testing.assert_allclose(
            levels.voice[2], 10 * np.log10(1.5 * amplitude**2 * counts), atol=1e-4
        )
        self.assertFalse(levels.audible.any())
        np.testing.assert_array_equal(levels.under, 0)

    def test_uncertain_projection_is_not_a_clean_second(self) -> None:
        wave = np.random.default_rng(271).normal(0, 0.04, (4 * RATE, 1))
        fit = {
            "power": np.full((8, 4), 1e-9),
            "chance": np.full((10, 8), 0.08),
            "band": np.ones((8, 4)),
        }
        levels = measure_spill(wave, wave, octave_fit=fit)
        np.testing.assert_allclose(
            levels.under, levels.voice - 10 * np.log10(0.08 / 4), atol=1e-5
        )
        self.assertIsNone(levels.rest_under)

    def test_each_rest_uses_its_own_signed_delay(self) -> None:
        rng = np.random.default_rng(97)
        band = rng.normal(0, 0.04, (5 * RATE, 2)).astype(np.float32)
        mono = band.mean(1, keepdims=True)
        first, second = 151, -208
        audio = 0.001 * np.roll(mono, first, axis=0)
        audio[2 * RATE :] = 0.01 * np.roll(mono, second, axis=0)[2 * RATE :]
        at = np.array([[0.2, 1.8], [2.1, 4.1]])
        result = measure_rests(
            audio, band, takes=[[0, 2, first], [2, 5, second]], at=at
        )
        np.testing.assert_array_equal(result.at, at)
        np.testing.assert_array_equal(result.lag_samples, [first, second])
        np.testing.assert_allclose(result.under, np.tile([60, 40], (7, 1)), atol=1e-4)
        self.assertTrue((result.band > 0).all())
        after = measure_rests(np.zeros_like(audio), band, delay_samples=0, at=at)
        np.testing.assert_array_equal(after.at, at)
        self.assertTrue(np.isfinite(after.under).all())
        self.assertGreater(float(after.under.min()), 100)

    def test_quiet_windows_and_band_controls(self) -> None:
        band = np.random.default_rng(129).normal(0, 0.05, (10 * RATE, 1))
        delay = 151
        recorded = np.roll(band, delay, axis=0) * 0.002
        for start in (1, 4, 7):
            recorded[RATE * start : RATE * (start + 1), 0] += 0.1 * np.sin(
                2 * np.pi * np.arange(RATE) * 715 / RATE
            )
        levels = measure_spill(recorded, band, delay_samples=delay)
        np.testing.assert_allclose(
            levels.rests.at, [[0.04, 0.96], [2.04, 3.96], [5.04, 6.96], [8.04, 9.96]]
        )
        np.testing.assert_allclose(levels.rests.under, -20 * np.log10(0.002), atol=1e-4)
        self.assertGreater(levels.own, levels.strange * 10)
        self.assertEqual(levels.pieces, 4)
        self.assertIsNotNone(levels.rest_under)
        np.testing.assert_allclose(
            levels.rest_under,
            levels.voice - levels.band - 20 * np.log10(0.002),
            atol=1e-3,
        )
        self.assertFalse(levels.sung[2])
        self.assertTrue(levels.sung[4])

    def test_closed_rests_do_not_predict_a_clean_vocal(self) -> None:
        rng = np.random.default_rng(193)
        band = rng.normal(0, 0.05, (10 * RATE, 1)).astype(np.float32)
        audio = 0.0002 * band
        for start in (1, 4, 7):
            audio[RATE * start : RATE * (start + 1), 0] += rng.normal(0, 0.06, RATE)
        fit = {
            "power": np.full((8, 10), 1e-8),
            "band": np.ones((8, 10)),
            "chance": np.ones((10, 8)),
        }
        levels = measure_spill(audio, band, delay_samples=0, octave_fit=fit)
        self.assertEqual(len(levels.rests.at), 4)
        self.assertEqual(levels.pieces, 0)
        self.assertIsNone(levels.rest_under)

    def test_muted_and_short_inputs_are_not_positive_evidence(self) -> None:
        rng = np.random.default_rng(513)
        for samples in (200, 4 * RATE):
            band = rng.normal(0, 0.05, (samples, 2)).astype(np.float32)
            levels = measure_spill(np.zeros((samples, 1)), band)
            self.assertFalse(levels.audible.any() or levels.sung.any())
            self.assertFalse(levels.under.any())
            self.assertIsNone(levels.rest_under)
            self.assertEqual(levels.rests.under.shape, (7, 0))
            self.assertEqual(levels.rests.at.shape, (0, 2))
