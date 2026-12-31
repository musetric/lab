from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.denoise_audio.parameters import RATE
from musetric_toolkit.multitracks import raw
from musetric_toolkit.multitracks.raw_rebuild import rebuild
from musetric_toolkit.multitracks.raw_takes import LINK, pcm_sha256, takes

FRAMES = 4000
SPLIT = [[1500, 200]]


class RawTakeTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root = self.home / "dataset"
        (self.root / "metadata").mkdir(parents=True)
        (self.root / "takes").mkdir()
        self.archive = self.home / "takes.zip"
        dice = np.random.default_rng(1)
        self.pcm = {
            "first": dice.integers(-9000, 9000, (FRAMES, 1), dtype="int16"),
            "second": dice.integers(-9000, 9000, (FRAMES, 2), dtype="int16"),
        }
        inputs = []
        with zipfile.ZipFile(self.archive, "w") as zipped:
            for index, (name, pcm) in enumerate(self.pcm.items()):
                wav = io.BytesIO()
                sf.write(wav, pcm, RATE, format="WAV", subtype="PCM_16")
                zipped.writestr(f"{name}.wav", wav.getvalue())
                member = self.home / f"{name}.wav"
                member.write_bytes(wav.getvalue())
                inputs.append(
                    {
                        LINK: name,
                        "raw_member": f"{name}.wav",
                        "raw_file_sha256": digest(member),
                        "raw_pcm_s32le_sha256": pcm_sha256(pcm.astype("<i4") << 16),
                        "raw_frames": FRAMES,
                        "raw_channels": pcm.shape[1],
                        "stereo_independent": pcm.shape[1] > 1,
                        "gain": 0.5,
                        "sides": [1.0, 0.8],
                        "crossfades": SPLIT,
                        "selected": [index],
                    }
                )
        self.spec = dict(
            archive_name="takes.zip",
            source_page="the page",
            archive_sha256=digest(self.archive),
            sample_rate=RATE,
            frames=FRAMES,
            channels=2,
            bits=24,
            inputs=inputs,
            final_gain=1.0,
            corrections_pcm24=[],
            corrected_frames=0,
            requires_monitor_subtraction=False,
        )
        role = pcm_sha256(self.role())
        self.spec |= dict(
            uncorrected_pcm_s32le_sha256=role, raw_role_pcm_s32le_sha256=role
        )
        self.write()

    def role(self) -> np.ndarray:
        ramp = np.clip((np.arange(FRAMES) - 1500 + 0.5) / 200, 0, 1)[:, None]
        first, second = (self.pcm[name] / 2**15 for name in ("first", "second"))
        mix = (first * (1 - ramp) + second * ramp) * 0.5 * [1.0, 0.8]
        return np.rint(mix * 2**23).astype("<i4") << 8

    def write(self) -> None:
        files = []
        for name, pcm in self.pcm.items():
            path = self.root / "takes" / f"{name}.flac"
            sf.write(path, pcm, RATE, subtype="PCM_16")
            files.append(
                dict(
                    id=name,
                    path=f"takes/{name}.flac",
                    sha256=digest(path),
                    sample_rate=RATE,
                    frames=len(pcm),
                    channels=pcm.shape[1],
                )
            )
        for table, rows in (
            ("files", files),
            ("processing", [dict(id="lead", raw_rebuild=self.spec)]),
        ):
            text = "".join(json.dumps(row) + "\n" for row in rows)
            (self.root / "metadata" / f"{table}.jsonl").write_text(text, "utf-8")

    def run_raw(self, *words: str) -> dict:
        raw.main_cli([str(self.root), "lead", *words, "--log-level", "error"])
        output = self.home / next(w for w in words if w.startswith("made"))
        return json.loads((output / "receipt.json").read_text("utf-8"))

    def test_the_dataset_and_the_archive_give_the_same_role(self) -> None:
        for archive in (None, self.archive):
            with self.subTest(archive=archive):
                role = rebuild(self.spec, takes(self.spec, self.root, archive))
                np.testing.assert_array_equal(role, self.role())

    def test_a_take_with_other_samples_is_refused(self) -> None:
        self.pcm["second"][3000, 1] += 1
        self.write()
        with self.assertRaisesRegex(ValueError, "second.wav PCM"):
            list(takes(self.spec, self.root, None))
        rebuild(self.spec, takes(self.spec, self.root, self.archive))

    def test_a_take_of_another_length_is_refused(self) -> None:
        self.pcm["first"] = self.pcm["first"][:-1]
        self.write()
        with self.assertRaisesRegex(ValueError, "dimensions in first.wav"):
            list(takes(self.spec, self.root, None))

    def test_the_command_takes_the_archive_only_when_it_is_given(self) -> None:
        with contextlib.chdir(self.home):
            linked = self.run_raw("made-1", "--role-only")
            zipped = self.run_raw("takes.zip", "--role-only", "made-2")
        self.assertEqual(linked["takes"], ["first", "second"])
        self.assertNotIn("archive_sha256", linked)
        self.assertEqual(zipped["archive_sha256"], self.spec["archive_sha256"])
        for told in (linked, zipped):
            self.assertEqual(
                told["role_pcm_s32le_sha256"], self.spec["raw_role_pcm_s32le_sha256"]
            )

    def test_without_takes_the_command_says_what_to_pass(self) -> None:
        del self.spec["inputs"][1][LINK]
        self.write()
        said = io.StringIO()
        with (
            contextlib.chdir(self.home),
            contextlib.redirect_stderr(said),
            self.assertRaises(SystemExit),
        ):
            self.run_raw("made-1", "--role-only")
        self.assertRegex(said.getvalue(), r"(?s)takes\.zip\s+from\s+the page")
        self.assertIn("--archive", said.getvalue())
        with contextlib.chdir(self.home):
            self.run_raw("takes.zip", "made-1", "--role-only")


if __name__ == "__main__":
    unittest.main()
