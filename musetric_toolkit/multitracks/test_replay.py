import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.cut_songs import given_to_the_noise
from musetric_toolkit.multitracks import noise, stems


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "metadata").mkdir(parents=True)
        samples = np.arange(4000, dtype=np.float64).reshape(-1, 2) / noise.SCALE
        self.audio = samples
        path = self.dataset / "fixture.flac"
        sf.write(path, samples, noise.RATE, subtype="PCM_24")
        info = dict(
            id="t0001",
            path=path.name,
            frames=len(samples),
            channels=2,
            sample_rate=noise.RATE,
            sha256=noise.digest(path),
        )
        (self.dataset / "metadata" / "files.jsonl").write_text(
            json.dumps(info), encoding="utf8"
        )
        self.event = dict(
            id="fixture",
            track=info["id"],
            target="aligned",
            sha256=info["sha256"],
            sample_rate=noise.RATE,
            method_ids=["window", "steady"],
            scope="interval",
            start_sample=10,
            end_sample=22,
            duration_samples=12,
            restrictions=["inspect_only"],
        )

    def test_end_excluded(self) -> None:
        out = self.root / "out"
        report = noise.separate(self.dataset, out, self.event, "window")
        excerpt, rate = sf.read(out / "excerpt.wav")
        self.assertEqual(rate, noise.RATE)
        np.testing.assert_array_equal(excerpt, self.audio[10:22])
        self.assertEqual(report["restrictions"], self.event["restrictions"])
        with self.assertRaises(FileExistsError):
            noise.separate(self.dataset, out, self.event, "window")

    def test_bad_reference(self) -> None:
        for change in [
            dict(scope="point"),
            dict(sha256="bad"),
            dict(sample_rate=1),
            dict(duration_samples=10),
            dict(method_ids=[]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                noise.separate(
                    self.dataset, self.root / "invalid", self.event | change, "window"
                )
        self.assertFalse((self.root / "invalid").exists())

    def test_recombination(self) -> None:
        out = self.root / "layers"
        estimate = np.rint(self.audio * noise.SCALE / 3) / noise.SCALE
        with patch.object(
            noise,
            "estimate",
            return_value=(
                {"estimate": estimate, "remainder": self.audio - estimate},
                {"level": np.nan, "exact_sum": True},
            ),
        ):
            report = noise.separate(self.dataset, out, self.event, "steady")
        self.assertIsNone(report["details"]["level"])
        a, _ = sf.read(out / "estimate.wav")
        b, _ = sf.read(out / "remainder.wav")
        np.testing.assert_array_equal(a + b, self.audio)
        np.testing.assert_array_equal(a * noise.SCALE, np.rint(estimate * noise.SCALE))

    def test_manual_assignment(self) -> None:
        zero = np.zeros_like(self.audio)
        sample = given_to_the_noise(zero, self.audio, noise.RATE, [[0.02, 0.025]])
        np.testing.assert_array_equal(sample[:200], zero[:200])
        np.testing.assert_array_equal(sample[900:1000], self.audio[900:1000])
        np.testing.assert_array_equal(sample[-200:], zero[-200:])

    def test_optional_recipe_fields(self) -> None:
        path = self.root / "processing.jsonl"
        source = {
            "id": "t0001",
            "groups": [{"inputs": [], "highpass": None}],
            "effect": None,
            "gain_db": 0,
        }
        path.write_text(json.dumps(source), encoding="utf8")
        record = stems.records(path)["t0001"]
        self.assertNotIn("effect", record)
        self.assertNotIn("highpass", record["groups"][0])
        self.assertEqual(record["gain_db"], 0)
