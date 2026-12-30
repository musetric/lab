import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from musetric_toolkit.denoise_audio import prepare_spill
from musetric_toolkit.denoise_audio.fit_spill import fit_spill
from musetric_toolkit.denoise_audio.fit_spill_timing import delay_peak
from musetric_toolkit.denoise_audio.headphone_band import FULL, RATE


class FitSpillTests(unittest.TestCase):
    def test_held_out_song_fit(self) -> None:
        rng = np.random.default_rng(21)
        band = rng.normal(0, 0.075, (14 * RATE, 1))
        voice = rng.normal(0, 0.003, band.shape)
        leakage = np.roll(band, 97, axis=0) * 0.025
        audio = np.rint((voice + leakage) * FULL) / FULL
        params, report = fit_spill(audio, band)
        self.assertTrue(report["detected"])
        self.assertEqual(report["delay_samples"], 97)
        self.assertEqual(params["model"], "song")
        self.assertEqual(len(report["octave_fit"]["power"]), 8)
        json.dumps([params, report], allow_nan=False)
        kept, removed, _ = prepare_spill.prepare_spill(audio, band, params)
        np.testing.assert_array_equal(kept + removed, audio)
        self.assertLess(np.linalg.norm(kept - voice), np.linalg.norm(leakage) * 0.8)

    def test_only_pauses(self) -> None:
        rng = np.random.default_rng(21)
        band = rng.normal(0, 0.075, (14 * RATE, 1))
        voice = rng.normal(0, 0.000003, band.shape)
        for a in (1, 5, 9):
            voice[a * RATE : (a + 2) * RATE] = rng.normal(0, 0.08, (2 * RATE, 1))
        audio = voice + np.roll(band, 97, axis=0) * 0.00175
        params, report = fit_spill(audio, band)
        self.assertTrue(report["detected"])
        self.assertEqual(report["delay_samples"], 97)
        self.assertEqual(params["model"], "rests")
        self.assertTrue(params["rests_only"])

    def test_decline_unrelated_silent_and_duplicate(self) -> None:
        rng = np.random.default_rng(653)
        band = rng.normal(0, 0.06, (14 * RATE, 1)).astype(np.float32)
        other = rng.normal(0, 0.06, band.shape)
        for audio in (other, np.zeros_like(band), band):
            params, report = fit_spill(audio, band)
            self.assertIsNone(params)
            self.assertFalse(report["detected"])
            json.dumps(report, allow_nan=False)

    def test_negative_delay(self) -> None:
        rng = np.random.default_rng(19)
        band = rng.normal(0, 0.06, 4 * RATE)
        lag, _ = delay_peak(-0.002 * np.roll(band, -113), band)
        self.assertEqual(lag, -113)

    def test_insufficient_rests_only_skips_refinement(self) -> None:
        voice = np.zeros(4 * RATE, np.float32)
        band = voice[None]
        params = dict(model="song", response=[[[0.0, 0.0]]])
        expected = torch.full((len(voice),), 0.1)
        with (
            patch.object(prepare_spill.spill_path, "pathway", return_value=expected),
            patch.object(prepare_spill.headphone_band, "band_in_the_voice") as refit,
        ):
            refit.side_effect = ValueError("too few rests to learn from")
            result = prepare_spill.estimate(voice, band, [], params)
            np.testing.assert_array_equal(result, expected.cpu().numpy())
            with self.assertRaisesRegex(ValueError, "too few rests"):
                prepare_spill.estimate(voice, band, [], dict(model="rests"))
            refit.side_effect = ValueError("bad shape")
            with self.assertRaisesRegex(ValueError, "bad shape"):
                prepare_spill.estimate(voice, band, [], params)

    def test_reject_bad_input(self) -> None:
        audio = np.zeros((13 * RATE, 1))
        for band in (audio[:-1], audio[:, 0], audio.astype(np.int16), audio + np.nan):
            with self.assertRaises(ValueError):
                fit_spill(audio, band)
