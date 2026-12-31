from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import pcm_hash
from musetric_toolkit.denoise_audio.parameters import SCALE
from musetric_toolkit.multitracks.raw_edits import repair


class RawEditTests(unittest.TestCase):
    def setUp(self) -> None:
        samples = np.tile([100, 0, -100, 0], 250) / SCALE
        self.audio = np.column_stack((samples, -samples))
        self.silence = np.zeros_like(self.audio)
        self.operation = dict(
            action="move_to_noise",
            start_sample=100,
            end_sample=900,
            low_hz=245,
            high_hz=255,
            explicit_fade_s=None,
        )
        self.before = dict(
            input=dict(sha256="source", pcm_s32le_sha256=pcm_hash(self.audio)),
            cleaned=dict(pcm_s32le_sha256=pcm_hash(self.audio)),
            taken=dict(pcm_s32le_sha256=pcm_hash(self.silence)),
        )
        self.after = dict(
            input=self.before["input"], cleaned=dict(sha256="target"), taken={}
        )
        self.row = dict(
            manual_review=dict(
                post_filter=dict(
                    input_sha256="source",
                    output_sha256="target",
                    operations=[self.operation],
                )
            ),
            raw_rebuild=dict(
                sample_rate=1000,
                frames=len(samples),
                channels=2,
                manual_repair_count=1,
                layers_before_manual=self.before,
                layers_after_manual=self.after,
            ),
        )

    def expected(self, cleaned: np.ndarray, taken: np.ndarray) -> None:
        self.after["cleaned"]["pcm_s32le_sha256"] = pcm_hash(cleaned)
        self.after["taken"]["pcm_s32le_sha256"] = pcm_hash(taken)

    def test_band_transfer_in_both_directions(self) -> None:
        moved = self.audio.copy()
        moved[:100] = 0
        moved[900:] = 0
        ramp = (1 - np.cos(np.arange(40) * np.pi / 40)) / 2
        moved[100:140] *= ramp[:, None]
        moved[861:901] *= ramp[::-1, None]
        moved = np.rint(moved * SCALE) / SCALE
        self.expected(self.audio - moved, moved)
        clean, noise = repair(self.row, self.audio, self.audio, self.silence)
        np.testing.assert_array_equal(clean + noise, self.audio)
        np.testing.assert_array_equal(noise, moved)
        self.operation["action"] = "move_to_voice"
        self.before["cleaned"], self.before["taken"] = (
            self.before["taken"],
            self.before["cleaned"],
        )
        self.expected(moved, self.audio - moved)
        clean, noise = repair(self.row, self.audio, self.silence, self.audio)
        np.testing.assert_array_equal(clean, moved)

    def test_restore_preserves_both_edges(self) -> None:
        self.operation["action"] = "restore_input"
        self.before["cleaned"], self.before["taken"] = (
            self.before["taken"],
            self.before["cleaned"],
        )
        voice = self.silence.copy()
        voice[100:900] = self.audio[100:900]
        self.expected(voice, self.audio - voice)
        clean, noise = repair(self.row, self.audio, self.silence, self.audio)
        np.testing.assert_array_equal(clean, voice)
        np.testing.assert_array_equal(noise + clean, self.audio)

    def test_an_inexact_input_is_repaired_when_asked(self) -> None:
        self.operation["action"] = "restore_input"
        near, silence = self.audio.copy(), self.silence
        near[500] += 1 / SCALE
        clean, noise = repair(self.row, near, silence, near, exact=False)
        np.testing.assert_array_equal(clean[100:900], near[100:900])
        np.testing.assert_array_equal(clean + noise, near)
        with self.assertRaisesRegex(ValueError, "pre-edit"):
            repair(self.row, near, silence, near)

    def test_mismatched_input_or_output(self) -> None:
        self.expected(self.audio, self.silence)
        with self.assertRaisesRegex(ValueError, "pre-edit"):
            repair(self.row, self.audio, self.silence, self.audio)
        with self.assertRaisesRegex(ValueError, "post-edit"):
            repair(self.row, self.audio, self.audio, self.silence)
