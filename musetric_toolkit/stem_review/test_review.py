import unittest

import numpy as np

from musetric_toolkit.stem_review.catalog import checked_windows, trial_for
from musetric_toolkit.stem_review.measure import compare, frame_power
from musetric_toolkit.stem_review.reference import loud_gain


class TestReview(unittest.TestCase):
    def test_last_partial_window_and_same_signal(self) -> None:
        wave = np.zeros((44101, 2), np.float32)
        wave[:, 1] = 0.1
        result = compare(wave, wave, wave, 44100)
        np.testing.assert_allclose(frame_power(wave, 44100), [0.005] * 5)
        np.testing.assert_allclose(result["input_db"], result["ours_db"])
        np.testing.assert_allclose(result["removed_db"], [-160] * 5)
        self.assertEqual(loud_gain(wave[:, 0], 44100), 1.0)

    def test_pitch_and_noise(self) -> None:
        signal = np.sin(2 * np.pi * 220 * np.arange(44100) / 44100).reshape(-1, 1)
        noise = np.random.default_rng(30).normal(size=signal.shape)
        result = compare(signal, signal, noise, 44100)
        self.assertGreater(result["input_periodic"].min(), 0.85)
        self.assertLess(result["reference_periodic"].max(), 0.4)
        self.assertTrue(np.all(result["input_flatness"] < result["reference_flatness"]))
        with self.assertRaises(ValueError):
            compare(signal, signal, noise[:-1], 44100)

    def test_half_open_bounds(self) -> None:
        row = {"id": "a", "frames": 8, "sample_rate": 4}
        window = {
            "kind": "strict",
            "start_sample": 4,
            "end_sample": 8,
            "duration_samples": 4,
            "start_s": 1,
            "end_s": 2,
            "sample_rate": 4,
        }
        spec = {"counted": True, "counted_windows": [window]}
        self.assertEqual(list(checked_windows(row, spec)), [window])
        spec["counted_windows"].append(window)
        with self.assertRaises(ValueError):
            list(checked_windows(row, spec))

    def test_selected_render_must_match_both_layers(self) -> None:
        trial = {
            "trial_id": "id",
            "layers": {"cleaned": {"sha256": "a"}, "taken": {"sha256": "b"}},
        }
        plan = {"id": "one", "noise_replays": [trial]}
        assessment = {"trial_id": "id", "cleaned_sha256": "a", "removed_sha256": "b"}
        self.assertEqual(trial_for(plan, assessment), trial)
        with self.assertRaises(ValueError):
            trial_for(plan, {**assessment, "removed_sha256": "x"})
        with self.assertRaises(ValueError):
            trial_for(plan, {"counted": True})

    def test_no_implicit_switch_to_pre_edit_audio(self) -> None:
        plan = {
            "id": "x",
            "raw_rebuild": {
                "trial_id": "t",
                "raw_role_flac_sha256": "a",
                "output_stage": "layers_after_manual",
            },
        }
        with self.assertRaises(ValueError):
            trial_for(
                plan,
                {
                    "trial_source": "raw_rebuild",
                    "mask_source_sha256": "a",
                    "trial_id": "t",
                    "output_stage": "layers_before_manual",
                },
            )
