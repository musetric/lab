import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.changes import BLOCK, activity, regions
from musetric_toolkit.stem_review.inspection import select_windows
from musetric_toolkit.stem_review.replay import (
    RATE,
    SCALE,
    checked_pair,
    checksum,
    replay,
    restored_noise,
    run,
)


class TestTrialReplay(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = np.zeros((RATE, 2), dtype=np.int32)
        self.stem = self.root / "stem.flac"
        self.output = self.root / "render"
        sf.write(self.stem, self.data, RATE, subtype="PCM_24")
        stamp = {"pcm_sha256": checksum(self.data), "frames": RATE}
        self.record = dict(
            input=dict(stamp),
            candidate=dict(stamp),
            removed=dict(stamp),
            algorithm="sustained",
            applied=True,
            status="measured",
        )

    def play(self) -> None:
        path = self.root / "test.json"
        data = {"version": 1, "track": "test", "steps": {"a": self.record}}
        path.write_text(json.dumps(data), encoding="utf8")
        replay(path, "a", self.stem, self.output, None)

    def test_pair(self) -> None:
        self.play()
        for key in ["candidate", "removed"]:
            samples = sf.read(self.output / (key + ".flac"), dtype="int32")[0]
            np.testing.assert_array_equal(self.data, samples)
        with self.assertRaises(FileExistsError):
            self.play()

    def test_wrong_stage(self) -> None:
        self.record["input"]["pcm_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "stage"):
            self.play()
        self.assertFalse(self.output.exists())

    def test_wrong_output(self) -> None:
        self.record["removed"]["pcm_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "differs"):
            self.play()
        self.assertFalse(self.output.exists())

    def test_clipping(self) -> None:
        with self.assertRaisesRegex(ValueError, "overflow"):
            checked_pair(self.record, self.data, -np.ones_like(self.data) * SCALE)

    def test_missing_band(self) -> None:
        with self.assertRaisesRegex(ValueError, "instrumental"):
            run(dict(algorithm="leakage"), self.data, None)

    def test_held(self) -> None:
        self.record["status"] = "skipped"
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.play()

    def test_regions(self) -> None:
        x = np.array([-66.0, -66.0, -35.0, -40.0, -31.0, -50.0])
        changes = regions(
            x, x - [6, 8, 0, 4, 0, 0], x - [7, 3, 15, 5, 13, 11], 6 * BLOCK - 9
        )
        self.assertEqual(
            [e["kind"] for e in changes],
            ["quiet_drop", "level_drop", "strong_estimate"],
        )
        self.assertEqual(changes[0]["peak_frame"], BLOCK)
        self.assertEqual(changes[0]["end_frame"], 2 * BLOCK)
        self.assertEqual(changes[-1]["end_frame"], 6 * BLOCK - 9)

    def test_no_change(self) -> None:
        self.assertEqual(activity(self.stem, self.stem)["regions"], [])

    def test_sparse_signal(self) -> None:
        levels = np.full(120, -160.0)
        levels[80:100] = -20.0
        bands = np.repeat(levels[:, None], 5, axis=1)
        source = dict(
            input_db=levels,
            ours_db=levels,
            reference_db=levels,
            input_bands=bands,
            ours_bands=bands,
            reference_bands=bands,
            input_periodic=np.ones_like(levels),
            removed_db=levels - 30,
            bleed_db=levels - 100,
        )
        report = select_windows(source, RATE, 120 * BLOCK)
        for window in report["windows"]:
            self.assertGreaterEqual(window["start_s"], 17)

    def test_restore(self) -> None:
        wave = np.rint(12000 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)).astype(
            np.int32
        )[:, None]
        operation = dict(
            action="move_to_voice",
            start_sample=RATE // 4,
            end_sample=3 * RATE // 4,
            low_hz=200,
            high_hz=600,
            explicit_fade_s=0.05,
        )
        prior = np.zeros_like(wave)
        removed = restored_noise(wave, prior, operation)
        np.testing.assert_array_equal(removed[: RATE // 4], wave[: RATE // 4])
        np.testing.assert_array_equal(removed[3 * RATE // 4 :], wave[3 * RATE // 4 :])
        self.assertLess(np.abs(removed[RATE // 3 : 2 * RATE // 3]).max(), 2)
        self.assertFalse(prior.any())

    def test_wrong_repair(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid voice"):
            restored_noise(
                self.data,
                self.data,
                dict(start_sample=-1, end_sample=20, action="move_to_voice"),
            )
        self.record["algorithm"] = "restore"
        with self.assertRaisesRegex(ValueError, "previous cleaned"):
            self.play()
