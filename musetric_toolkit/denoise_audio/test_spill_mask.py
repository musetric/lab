from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.denoise_audio.inference import Inputs, denoise
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.denoise_audio.spill_mask import MEASURED, SOFT, assess


def octaves(values: list[float]) -> list[list[float]]:
    return [values] * 5


def recording() -> dict:
    return dict(
        sung=[True] * 4,
        voice_db=octaves([-35] * 4),
        band_db=octaves([-15] * 4),
        under_db=octaves([53, 52.99, 33, 32.99]),
        allow_measured=True,
        allow_soft=True,
    )


class TestAssessment(unittest.TestCase):
    def test_separate_relaxed_labels(self) -> None:
        data = recording()
        self.assertEqual(assess(data).kinds, ["strict", SOFT, SOFT, "out"])
        data["fit"] = {"song_filter": False}
        self.assertEqual(assess(data).kinds, ["strict", MEASURED, MEASURED, "out"])
        data["blind"] = "pitch corrected"
        self.assertEqual(assess(data).kinds, ["strict", "out", "out", "out"])

    def test_quiet_octave_and_exclusion(self) -> None:
        data = recording()
        data["previous_exclusions_s"] = [[0, 0.1]]
        data["under_db"][0] = [53, 33, 0, 0]
        self.assertEqual(assess(data).kinds, ["out", SOFT, "out", "out"])
        data["audible"] = [True, False, True, True]
        self.assertEqual(
            assess(data).intervals(), [dict(start_s=0, end_s=4, kind="out")]
        )

    def test_timing_proof_and_credit_limit(self) -> None:
        step = dict(
            song_filter=True,
            sure_rests=5,
            off_rests=0,
            wander_ms=0.25,
            kept=[1] * 5,
            taken=[True] * 5,
            left_db=[-30] * 5,
        )
        data = dict(
            recording(),
            fit=step,
            under_db=octaves([44, 43, 44, 43]),
            allow_measured=False,
        )
        self.assertEqual(assess(data).kinds, ["strict", "out", "strict", "out"])
        step["off_rests"] = 1
        self.assertEqual(assess(data).kinds, ["out"] * 4)

    def test_unmeasured_note_and_tick(self) -> None:
        data = dict(
            recording(),
            voice_db=octaves([-14, -35, -35, -35]),
            notes=dict(level_db=[None, -52, None, None, None], near_seconds=[]),
        )
        self.assertEqual(assess(data).kinds, ["strict", "out", "out", "out"])
        data["beats"] = dict(removed=False, under_db=octaves([49, 90, 90, 90]))
        self.assertEqual(assess(data).kinds, ["out"] * 4)

    def test_remaining_rests_and_human_marks(self) -> None:
        data = dict(recording(), sung=[False] * 4, rest_overrides=[[0, 1, "music"]])
        data["rests"] = dict(at_s=[[0, 4]], band_power=[[1]] * 7, under_db=[[50]] * 7)
        data["remaining_rests"] = dict(data["rests"], under_db=[[53]] * 7)
        out = assess(data)
        self.assertFalse(out.original_rest_ok.any())
        self.assertEqual(out.kinds, ["rest music"] + ["rest good"] * 3)
        self.assertEqual(len(out.intervals()), 2)

    def test_malformed(self) -> None:
        for key, bad in (
            ("sung", [False]),
            ("voice_db", octaves([np.nan] * 4)),
            ("band_db", None),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                assess({**recording(), key: bad})


class TestLeakage(unittest.TestCase):
    def test_silent_reference(self) -> None:
        audio = np.random.default_rng(31).normal(scale=0.01, size=(4 * RATE, 1))
        ref = Inputs(np.zeros_like(audio))
        output = denoise(audio, RATE, "leakage", inputs=ref)
        self.assertFalse(output.estimate.any())
        np.testing.assert_array_equal(output.remainder, audio)
        self.assertTrue(output.details["analysis"]["review_required"])
        self.assertFalse(output.details["analysis"]["fit"]["detected"])

    def test_invalid_reference(self) -> None:
        audio = np.zeros((4 * RATE, 1))
        for rate, ref in ((RATE, None), (RATE, audio[1:]), (32000, audio)):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                denoise(audio, rate, "leakage", inputs=Inputs(ref))
