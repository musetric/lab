import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.inspection import inspect
from musetric_toolkit.stem_review.sustained import RATE, SCALE, reduce_sustained
from musetric_toolkit.stem_review.workbench import Session, digest


class TestReviewQueue(unittest.TestCase):
    def setUp(self) -> None:
        location = tempfile.TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.folder = Path(location.name)
        self.samples = np.arange(2000).reshape(1000, 2) * 256
        self.audio = self.folder / "source.flac"
        sf.write(self.audio, self.samples.astype(np.int32), RATE, subtype="PCM_24")
        self.hash = digest(self.audio)
        item = dict(
            id="a",
            layers={"voice": {"file": str(self.audio), "sha256": self.hash}},
            data={},
            summary={"rate": RATE, "frames": 1000},
            images={},
        )
        (self.folder / "queue.json").write_text(json.dumps([item]), encoding="utf8")
        self.session = Session(self.folder)

    def test_lossless_range(self) -> None:
        wav, _ = self.session.resource("/audio/a/voice?start=12&end=19")
        decoded, rate = sf.read(io.BytesIO(wav))
        self.assertEqual(rate, RATE)
        np.testing.assert_array_equal(decoded, self.samples[12:19] / (1 << 31))
        with self.assertRaises(KeyError):
            self.session.resource("/audio/a/other?start=0&end=1")
        with self.assertRaises(ValueError):
            self.session.audio("a", "voice", 0, 1001)
        self.audio.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.session.audio("a", "voice", 0, 1)

    def test_alignment_and_fingerprint(self) -> None:
        paths = {name: self.audio for name in ("input", "ours", "ref")}
        target = self.folder / "metrics"
        report = inspect(paths, target)
        self.assertEqual(report["sha256"]["ours"], self.hash)
        self.assertEqual(report["windows"][0]["end_s"], 1000 / RATE)
        with self.assertRaises(FileExistsError):
            inspect(paths, target)

    def test_append_only(self) -> None:
        vote = dict(
            id="a",
            mode="voice",
            value="accept",
            start=0,
            end=8,
            sha256=self.hash,
            note="a",
        )
        self.session.vote(vote)
        self.session.vote({**vote, "value": "undo"})
        self.assertEqual(
            [row["value"] for row in self.session.votes()], ["accept", "undo"]
        )
        for changes in [{"start": 8}, {"sha256": "bad"}, {"value": "no"}]:
            with self.assertRaises(ValueError):
                self.session.vote({**vote, **changes})


class TestSustain(unittest.TestCase):
    def test_noise_only_and_pure_tone(self) -> None:
        noise = np.random.default_rng(15).normal(0, 0.01, (RATE * 2, 1))
        t = np.arange(2 * RATE) / RATE
        tone = (
            0.1 * np.sin(2 * np.pi * 226 * t) + 0.009 * np.sin(2 * np.pi * 2260 * t)
        )[:, None]
        for source in (tone, noise, np.zeros_like(noise)):
            pcm = np.rint(source * SCALE).astype(np.int32)
            result = reduce_sustained(pcm, RATE)
            np.testing.assert_array_equal(result.voice, pcm)
        mixture = np.rint((tone + noise) * SCALE).astype(np.int32)
        cut = reduce_sustained(mixture, RATE)
        np.testing.assert_array_equal(mixture, cut.voice + cut.removed)
        self.assertLess(np.linalg.norm(cut.voice / SCALE - tone), np.linalg.norm(noise))
