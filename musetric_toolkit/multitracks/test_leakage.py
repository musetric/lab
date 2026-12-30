from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.multitracks.leakage import preparation_for, replay


class TestReplay(unittest.TestCase):
    def test_verify_boundaries_and_hashes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            relative = "metadata/leakage/t1.json"
            path = root / relative
            path.parent.mkdir(parents=True)
            source = "e" * 64
            evidence = dict(
                voice_db=[[-20]] * 5,
                band_db=[[-25]] * 5,
                sung=[True],
                under_db=[[55]] * 5,
            )
            data = dict(
                schema=1, track_id="t1", source_sha256=source, evidence=evidence
            )
            path.write_text(json.dumps(data), encoding="utf8")
            interval = dict(
                start_s=0, end_s=1, kind="strict", start_sample=0, end_sample=RATE - 1
            )
            meta = dict(
                track_id="t1",
                aligned_sha256=source,
                source_sha256=source,
                source_match="aligned_exact",
                sample_rate=RATE,
                seconds=1,
                frames=RATE - 1,
                evidence_path=relative,
                evidence_sha256=digest(path),
                group="excluded",
                layer_match="no_layer",
                model_available=False,
                intervals=[interval],
                step_under_singing=False,
                headphones="none found",
                unclassified_tail_frames=0,
            )
            row = dict(id="t1", leakage=meta, flac_sha256=source)
            result = replay(root, row)
            self.assertEqual(result["counts"], {"strict": 1})
            self.assertEqual(result["group"], "excluded")
            with self.assertRaisesRegex(ValueError, "No confirmed settings"):
                preparation_for(row)
            interval["end_sample"] = RATE
            with self.assertRaisesRegex(ValueError, "assessment differs"):
                replay(root, row)
            path.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                replay(root, row)

    def test_reference_binding(self) -> None:
        fit = dict(
            id="f1",
            reference_sha256="d" * 64,
            reference="t2",
            parameters_json='{"model":"rests"}',
        )
        meta = dict(
            model_available=True,
            layer_match="replay_exact",
            headphone_model_id="f1",
            band_sha256=fit["reference_sha256"],
            band_track_id="t2",
        )
        row = dict(leakage=meta, headphone_models=[fit])
        self.assertEqual(preparation_for(row)["preparation"], {"model": "rests"})
        meta["band_track_id"] = "t3"
        with self.assertRaisesRegex(ValueError, "instrumental reference"):
            preparation_for(row)
