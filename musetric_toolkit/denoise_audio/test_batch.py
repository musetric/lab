import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from musetric_toolkit.denoise_audio import batch
from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.denoise_audio.editions.profiles import STEADY_CUT
from musetric_toolkit.denoise_audio.parameters import DEFAULT_PROFILE, RATE, SCALE

PROFILE = "b89597d9932e"
FULL = {
    "borders_s": [],
    "rests_s": [],
    "lines_alone_s": [],
    "named_hz": [],
    "stays_hz": [],
    "untouched_s": [[1, 2]],
    "given_s": [],
    "vocal": True,
    "borrowed_rests": None,
    "profile": PROFILE,
    "mute_frames": [],
}
LENT = {"borrowed_rests": {"track": "lead", "seconds": [[0, 0.5]], "gain_db": -6}}


def hiss(seconds: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(size=(round(seconds * RATE), 2))
    return np.rint(0.01 * noise * SCALE) / SCALE


class Batch(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seen: list[dict] = []
        cuts = {PROFILE: self.cut, DEFAULT_PROFILE: self.cut}
        self.enterContext(patch.dict(STEADY_CUT, cuts))
        for seed, name in enumerate(("lead", "double")):
            sf.write(self.home / f"{name}.flac", hiss(5, seed), RATE, subtype="PCM_24")

    def cut(self, audio: np.ndarray, _rate: int, **known: object) -> tuple:
        self.seen.append(known)
        return np.rint(audio * 0.4 * SCALE) / SCALE, {"floor_not_known_s": [[0, 1]]}

    def run_list(self, *rows: dict, more: tuple[str, ...] = ()) -> int:
        listed = self.home / "list.jsonl"
        listed.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
        folders = [str(listed), str(self.home / "out"), "--root", str(self.home)]
        try:
            batch.main_cli([*folders, "--device", "cpu", *more])
        except SystemExit as ended:
            return int(ended.code)
        return 0

    def row(self, name: str, settings: dict | None = None, **more: object) -> dict:
        return {
            "id": name,
            "path": f"{name}.flac",
            "noise_settings": FULL if settings is None else settings,
            **more,
        }

    def told(self, name: str) -> dict:
        return json.loads((self.home / "out" / name / "cut.json").read_text("utf-8"))

    def test_a_folder_holds_layers_that_add_up_and_what_made_them(self) -> None:
        sha256 = digest(self.home / "lead.flac")
        row = self.row("lead", noise_target_sha256=sha256)
        self.assertEqual(self.run_list(row), 0)
        self.assertEqual([one.name for one in (self.home / "out").iterdir()], ["lead"])
        was, cleaned, taken = (
            sf.read(self.home / "out/lead" / f"{name}.flac", dtype="int32")[0] // 256
            for name in ("as-it-was", "cleaned", "taken")
        )
        np.testing.assert_array_equal(was, cleaned + taken)
        np.testing.assert_array_equal(taken[RATE : 2 * RATE], 0)
        self.assertGreater(np.abs(taken[2 * RATE :]).max(), 0)
        told = self.told("lead")
        self.assertEqual(told["noise_settings"], FULL)
        self.assertEqual(told["parameters"]["profile"], PROFILE)
        self.assertEqual((told["recording_sha256"], told["steps_off"]), (sha256, 0))
        self.assertEqual(told["told"], {"floor_not_known_s": [[0, 1]]})
        code = Path(batch.__file__)
        self.assertEqual(told["code_sha256"]["batch"], digest(code))
        self.assertIn("editions/steady_cut_576061", told["code_sha256"])

    def test_a_run_goes_on_after_a_fault_and_begins_where_it_ended(self) -> None:
        rows = (self.row("gone"), self.row("lead"), {"id": "spare"})
        self.assertEqual(self.run_list(*rows), 1)
        self.assertFalse((self.home / "out/gone").exists())
        first = (self.home / "out/lead/cut.json").stat().st_mtime_ns
        sf.write(self.home / "gone.flac", hiss(5, 3), RATE, subtype="PCM_24")
        self.assertEqual(self.run_list(*rows), 0)
        self.assertTrue((self.home / "out/gone").exists())
        self.assertEqual((self.home / "out/lead/cut.json").stat().st_mtime_ns, first)
        self.assertEqual(len(self.seen), 2)

    def test_a_folder_cut_with_other_settings_is_not_taken_for_this_one(self) -> None:
        self.assertEqual(self.run_list(self.row("lead")), 0)
        for other in ({}, FULL | {"rests_s": [[0, 1]]}):
            with self.subTest(other=other):
                self.assertEqual(self.run_list(self.row("lead", other)), 1)
        self.assertEqual(self.told("lead")["noise_settings"], FULL)

    def test_a_stop_file_ends_the_run_before_the_next_row(self) -> None:
        (self.home / "out").mkdir()
        (self.home / "out/stop").touch()
        self.assertEqual(self.run_list(self.row("lead")), 0)
        self.assertFalse((self.home / "out/lead").exists())

    def test_rests_are_lent_by_a_recording_known_by_its_id(self) -> None:
        files = self.home / "files.jsonl"
        lead = {"id": "lead", "path": "lead.flac"}
        lead["sha256"] = digest(self.home / "lead.flac")
        files.write_text(json.dumps(lead) + "\n", "utf-8")
        row = self.row("double", LENT)
        self.assertEqual(self.run_list(row), 1)
        self.assertEqual(self.run_list(row, more=("--files", str(files))), 0)
        lent = hiss(5, 0)[: RATE // 2] * 10 ** (-6 / 20)
        np.testing.assert_allclose(self.seen[0]["rests_beside"], lent, atol=1e-12)
        told = self.told("double")
        self.assertEqual(told["donor_sha256"], [lead["sha256"]])
        self.assertEqual(told["noise_settings"], LENT)
        self.assertEqual(told["parameters"]["profile"], DEFAULT_PROFILE)

    def test_another_version_of_a_recording_is_refused(self) -> None:
        row = self.row("lead", noise_target_sha256="0" * 64)
        self.assertEqual(self.run_list(row), 1)
        self.assertEqual(self.seen, [])

    def test_an_id_stays_inside_the_output(self) -> None:
        self.assertTrue(batch.names_a_folder("song/dry_lead"))
        for name in ("../lead", "/lead", "a//b", "stop", "c:lead", "a\\b", ""):
            with self.subTest(name=name):
                self.assertFalse(batch.names_a_folder(name))


if __name__ == "__main__":
    unittest.main()
