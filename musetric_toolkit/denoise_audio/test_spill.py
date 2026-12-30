import unittest

import numpy as np

from musetric_toolkit.denoise_audio.headphone_band import FULL, RATE
from musetric_toolkit.denoise_audio.prepare_spill import (
    check_preparation,
    fade_manual,
    in_rests,
)
from musetric_toolkit.denoise_audio.spill import split_spill


class SpillTests(unittest.TestCase):
    def test_spill_in_both_layers(self) -> None:
        rng = np.random.default_rng(912)
        samples = (4 * RATE, 1)
        band = np.rint(rng.normal(0, 0.04 * FULL, samples)) / FULL
        spill = np.roll(band, 85, axis=0) * 0.02
        voice = np.zeros(samples)
        rests = [(0.0, 1.0), (2.0, 3.0)]
        for _, end in rests:
            start = round(end * RATE)
            voice[start : start + RATE] = rng.normal(0, 0.09, (RATE, 1))
        room = rng.normal(0, 0.00003, samples)
        audio = np.rint((voice + spill + room) * FULL) / FULL
        cut = np.rint((voice + spill * 0.6) * FULL) / FULL
        kept, noise, bleed, details = split_spill(audio, cut, band, rests)
        self.assertTrue(details["fits"])
        self.assertTrue(np.array_equal(kept + noise + bleed, audio))
        self.assertGreater(np.sum(bleed * spill), 0)
        self.assertLess(np.linalg.norm(kept - voice), np.linalg.norm(cut - voice))
        self.assertLess(
            np.linalg.norm(noise - room), np.linalg.norm(audio - cut - room)
        )

    def test_distinct_fades_for_manual_and_rest_fits(self) -> None:
        layer = np.full(RATE, FULL // 4)
        manual = fade_manual(layer.copy())
        rests = in_rests(layer, [(0.0, 1.0)])
        edge = round(0.03 * RATE)
        self.assertEqual(manual[edge], layer[edge])
        self.assertLess(rests[edge], layer[edge])
        for result in (manual, rests):
            np.testing.assert_array_equal(result, result[::-1])

    def test_mismatched_fit_is_rejected(self) -> None:
        params = {"model": "rests", "rests_only": True, "gated_s": [[4.0, 5.0]]}
        with self.assertRaisesRegex(ValueError, "outside audio"):
            check_preparation(params, 4 * RATE, 1)
        with self.assertRaisesRegex(ValueError, "unknown spill"):
            check_preparation({**params, "response": []}, 5 * RATE, 2)
