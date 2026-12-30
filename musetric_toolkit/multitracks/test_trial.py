import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.audio_io import digest, pcm_hash
from musetric_toolkit.denoise_audio.parameters import DEFAULT_PROFILE, RATE, SCALE
from musetric_toolkit.multitracks.trial import replay


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "dataset"
        self.meta = self.dataset / "metadata"
        self.meta.mkdir(parents=True)
        audio = self.dataset / "test.flac"
        self.wave = np.arange(RATE * 4 * 2).reshape(-1, 2) / SCALE
        sf.write(audio, self.wave, RATE, subtype="PCM_24")
        self.info = dict(
            id="id",
            path=audio.name,
            sha256=digest(audio),
            frames=len(self.wave),
            sample_rate=RATE,
            channels=2,
        )
        self.save("files", self.info)
        self.save("originals", {"noise_replays": []})
        self.run_data = dict(
            id="id",
            trial_id="item",
            profile_id=DEFAULT_PROFILE,
            engine_profile=DEFAULT_PROFILE,
            sample_rate=RATE,
            frames=100,
            channels=2,
            source_sha256=digest(audio),
            analysis_pcm_s32le_sha256=pcm_hash(self.wave),
            filter_id="steady",
            settings={"vocal": True, "fit_hz": None},
            input_relation="excerpt",
            first_frame=100,
            process_full_then_crop=True,
            layers={
                "taken": {"pcm_s32le_sha256": pcm_hash(self.wave[100:200])},
                "cleaned": {"pcm_s32le_sha256": pcm_hash(np.zeros((100, 2)))},
            },
        )
        self.plan = {"id": "id", "noise_replays": [self.run_data]}
        self.save("processing", self.plan)

    def save(self, name, row):
        (self.meta / (name + ".jsonl")).write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )

    def test_full_first(self):
        out = self.root / "match"
        with patch(
            "musetric_toolkit.denoise_audio.inference.cut_layer",
            side_effect=lambda x, *_: (x, {}),
        ) as cut:
            info = replay(self.dataset, "item", out, flac=True)
        self.assertEqual(len(cut.call_args.args[0]), len(self.wave))
        self.assertTrue(info["archive_match"])
        self.assertTrue(info["exact_sum"])
        np.testing.assert_array_equal(
            sf.read(out / "taken.flac")[0], self.wave[100:200]
        )

    def test_conservation_does_not_prove_replay(self):
        with patch(
            "musetric_toolkit.denoise_audio.inference.cut_layer",
            side_effect=lambda x, *_: (x * 0, {}),
        ):
            info = replay(self.dataset, "item", self.root / "different")
        self.assertTrue(info["exact_sum"])
        self.assertFalse(info["archive_match"])

    def test_reject_mismatch(self):
        for field in ["source_sha256", "analysis_pcm_s32le_sha256", "engine_profile"]:
            with self.subTest(field=field), patch.dict(self.run_data, {field: None}):
                self.save("processing", self.plan)
                with self.assertRaises(ValueError):
                    replay(self.dataset, "item", self.root / "invalid")
                self.assertFalse((self.root / "invalid").exists())
        self.plan["noise_replays"].append(self.run_data)
        self.save("processing", self.plan)
        with self.assertRaises(ValueError):
            replay(self.dataset, "item", self.root / "duplicate")
