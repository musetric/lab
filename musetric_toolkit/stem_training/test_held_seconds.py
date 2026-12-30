from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from musetric_toolkit.stem_training import held_seconds
from musetric_toolkit.stem_training.held_seconds import (
    CLEAN_SOUND,
    NOISE,
    listed,
    that_forbid,
)
from musetric_toolkit.stem_training.never_noise import listed as never_listed
from musetric_toolkit.stem_training.never_noise import never_in
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

ROWS = [
    {"voice": "first.dry_lead", "from": 45.6, "to": 54.4, "reason": "hum"},
    {"voice": "first.dry_lead", "from": 20.6, "to": 25.2, "reason": "a tone"},
    {
        "voice": "second.dry_lead",
        "from": 1.0,
        "to": 2.0,
        "reason": "notes",
        "of": "aaa",
    },
]


class HeldSeconds(unittest.TestCase):

    def test_a_held_stretch_gives_no_noise_whatever_cut_it_names(self):
        for row in (row for row in that_forbid(NOISE) if "." in row["voice"]):
            song, track = row["voice"].split(".")
            for file in (
                f"first-training/cleaner/all-9/{song}/{track}/cut-out.flac",
                f"round-7/stems/{song}/{track}.flac",
            ):
                self.assertIn(
                    (row["from"], row["to"]),
                    never_in(
                        {
                            "noise": f"somebody: {song} {track}",
                            "file": file,
                            "from": 0,
                            "to": 1,
                        }
                    ),
                )

    def test_a_take_is_known_under_each_of_its_microphones(self):
        rows = [
            {
                "voice": "Verdi_FL1",
                "from": 2,
                "to": 3,
                "reason": "others play",
                "forbids": NOISE,
            }
        ]
        never_listed.cache_clear()
        with patch.object(held_seconds, "listed", return_value=rows):
            found = [
                never_in({"file": f"takes/{name}.wav", "from": 0, "to": 9})
                for name in (
                    "Verdi_FL1-010",
                    "Verdi_FL1",
                    "x/Verdi_FL1/002",
                    "Verdi_FL10-010",
                    "Donizetti_FL1-010",
                )
            ]
        never_listed.cache_clear()
        self.assertEqual(found, [[(2, 3)]] * 3 + [[]] * 2)

    def test_a_row_without_a_reason_or_a_length_stops_everything(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "held.json"
            for wrong in (
                {"reason": ""},
                {"to": 20.0},
                {"voice": "Verdi_FL1"},
                {"voice": "Verdi_FL1", "forbids": CLEAN_SOUND},
                {"forbids": "sound"},
            ):
                path.write_text(json.dumps([{**ROWS[1], **wrong}]), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "a held stretch needs"):
                    listed.__wrapped__(path)


if __name__ == "__main__":
    unittest.main()
