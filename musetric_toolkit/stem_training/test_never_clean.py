from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from musetric_toolkit.stem_training import never_clean as lists
from musetric_toolkit.stem_training.never_clean import never_clean, recording_of
from musetric_toolkit.stem_training.noise_lesson import LEARNING, TESTING, not_heard
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

REFUSED = [
    {"files": "Opera_.*-006.wav", "known_as": "Opera .*|n15", "why": "it clicks"}
]
HORN = {
    "song": "Opera horn",
    "track": "HR_2",
    "file": "horn.npy",
    "made_from": ["a"],
    "sha256": "b",
}


class NeverClean(unittest.TestCase):
    def test_a_microphone_is_refused_and_another_of_the_same_take_is_not(self) -> None:
        said = never_clean(
            {**HORN, "recordings": ["elsewhere/Opera_HR_2-006.wav"]}, REFUSED
        )
        self.assertEqual(said, "Opera_HR_2-006.wav is never clean: it clicks")
        self.assertEqual(
            never_clean({**HORN, "recordings": ["HR_2/Opera_HR_2-003.wav"]}, REFUSED),
            "",
        )

    def test_a_take_that_does_not_name_its_microphone_is_refused(self) -> None:
        for row in (
            HORN,
            {**HORN, "recordings": [""]},
            {"song": "n15", "track": "instrumental"},
        ):
            self.assertIn("nobody says which recording", never_clean(row, REFUSED))
        self.assertEqual(never_clean({"song": "piano", "track": "keys"}, REFUSED), "")

    def test_a_song_that_stays_out_is_refused_with_good_recordings_too(
        self,
    ) -> None:
        out = [
            {"known_as": "n15", "however_made": True, "why": "its rests are too loud"}
        ]
        self.assertEqual(
            never_clean({"song": "n15", "recordings": ["Opera_HO4-008.wav"]}, out),
            "n15 is never clean: its rests are too loud",
        )
        self.assertEqual(never_clean(HORN, out), "")

    def test_the_lesson_and_the_check_ask_it_before_any_answer_by_ear(self) -> None:
        with mock.patch.object(lists, "listed", lambda: REFUSED):
            for half in (LEARNING, TESTING):
                row = {**HORN, "half": half, "recordings": ["Opera_HR_2-006.wav"]}
                self.assertIn("is never clean", not_heard(row))

    def test_a_recording_is_told_by_the_file_beside_the_take_or_by_its_own_name(
        self,
    ) -> None:
        take = Path(self.enterContext(tempfile.TemporaryDirectory())) / "Opera_HO4.wav"
        self.assertEqual(recording_of(take), "")
        take.with_suffix(".json").write_text(
            json.dumps({"recording": "HO_04/Opera_HO4-006.wav"}), encoding="utf-8"
        )
        self.assertEqual(recording_of(take), "HO_04/Opera_HO4-006.wav")
        self.assertEqual(recording_of(Path("Opera_TRP2-006.wav")), "Opera_TRP2-006.wav")
