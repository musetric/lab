from __future__ import annotations

import unittest
from collections import defaultdict
from unittest import mock

import numpy as np

from musetric_toolkit.stem_training import data_audit
from musetric_toolkit.stem_training.data_audit import AT_A_PLACE, Audit, percent
from musetric_toolkit.stem_training.diagnostics.file_quality import held_at_the_peak


def audit(heard: dict, finds: dict, spent: dict) -> Audit:
    made = Audit.__new__(Audit)
    stems = {"dry_lead": {}, "double_harmony": {}, "instrumental": {}}
    made.songs = {name: {"stems": stems} for name in ("a01", "x18low")}
    made.quality = {
        (name, stem): {"seconds": 180.0} for name in made.songs for stem in stems
    }
    made.__dict__ |= {"heard": heard, "finds": defaultdict(dict, finds), "spent": spent}
    return made


class DataAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.object(data_audit, "told_about", lambda _: {}))

    def test_what_was_named_goes_before_what_a_measure_finds(self) -> None:
        whole = {"dry_lead": {"breath, mouth"}, "double_harmony": {"nothing beside it"}}
        self.assertEqual(
            audit({"a01": whole}, {"a01": {"noise": {"dry_lead"}}}, {}).tier("a01"), "A"
        )
        self.assertEqual(
            audit({"a01": {"dry_lead": {"breath, mouth"}}}, {}, {}).tier("a01"),
            "A, in part",
        )
        self.assertEqual(
            audit(
                {"a01": {"dry_lead": {f"{AT_A_PLACE}quiet instrumental"}}}, {}, {}
            ).tier("a01"),
            "C1",
        )

    def test_a_place_with_a_reverb_is_no_whole_hearing_and_no_fault(self) -> None:
        heard = {"a01": {"dry_lead": {f"{AT_A_PLACE}reverb or echo"}}}
        self.assertEqual(audit(heard, {}, {"a01": 200.0}).tier("a01"), "B")
        self.assertEqual(audit(heard, {}, {"a01": 100.0}).tier("a01"), "D")
        self.assertEqual(
            audit(heard, {"a01": {"noise": {"dry_lead"}}}, {"a01": 200.0}).tier("a01"),
            "C2",
        )

    def test_items_of_the_pages_find_their_song(self) -> None:
        made = audit({}, {}, {})
        self.assertEqual(
            [
                made.song_of(item)
                for item in ("seta01", "a01-2", "a01-old", "x18low", "zz")
            ],
            ["a01", "a01", "a01", "x18low", None],
        )

    def test_small_shares_keep_a_digit(self) -> None:
        self.assertEqual([percent(0.0304), percent(0.5)], ["3.0%", "50%"])

    def test_peaks_held_for_three_samples_are_counted(self) -> None:
        audio = np.zeros((100, 2))
        audio[10:13, 0] = audio[40:44, 0] = 0.5
        audio[60:62, 0] = 0.5
        self.assertEqual(held_at_the_peak(audio), 2)
