from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from musetric_toolkit.stem_training import kept_back as keeping
from musetric_toolkit.stem_training import second_guard
from musetric_toolkit.stem_training.kept_back import kept_back
from musetric_toolkit.stem_training.played import HARD, SOFT
from musetric_toolkit.stem_training.second_guard import FIRST, first_violins, told


def pinned(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def take(group: str, place: str, where: str, music: str = "Bach") -> dict:
    return {
        "name": f"{group} {where}",
        "take": group,
        "where": where,
        "kind": "violin",
        "group": group,
        "place": place,
        "music": music,
        "moves": 9.0,
        "vibrato": 9.0,
        "held_s": 4.0,
        "height": 400,
        "line": 0.9,
        "file": f"studies/{group}.wav",
        "sha256": pinned(group),
        "at": 3,
    }


GUARD = [
    take(f"gh-p{number:03}", FIRST, where)
    for number in range(1, 8)
    for where in ("lively", "still")
] + [take(f"cn-{number}", "Paris, scales", "lively") for number in range(1, 5)]
FREE = [take("free-1", "Bonn", "lively")]


class SecondGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, rows in (
            ("second_guard", GUARD),
            ("other_violins", FREE),
            ("authors", []),
        ):
            (self.folder / f"{name}.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )
        for module, name, value in (
            (second_guard, "GUARD", "second_guard"),
            (second_guard, "FREE", "other_violins"),
            (keeping, "GUARD", "second_guard"),
            (keeping, "AUTHORS_FILE", "authors"),
        ):
            self.enterContext(
                mock.patch.object(module, name, self.folder / f"{value}.json")
            )
        for cached in (
            second_guard.guard,
            second_guard.beside,
            keeping.pins,
            keeping.names_of,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def test_a_player_of_the_guard_is_found_wherever_he_stands(self) -> None:
        pin = GUARD[0]["sha256"]
        for told_of in (
            {
                "song": "z01",
                "stems": {"instrumental": {"file": "clips/z01.flac", "sha256": pin}},
            },
            [
                {
                    "name": "violin-1",
                    "player": "participant 006 of the study of Ghent",
                    "file": "clips/z02.flac",
                }
            ],
            {
                "round-30": [
                    {
                        "name": "z03",
                        "heard": {
                            "voices": [],
                            "band": [
                                "first violin section leader of the study of Ghent"
                            ],
                        },
                    }
                ]
            },
            {"voices": {"z04": {"lead": {"of": pin}}}},
            {"gh-p010": {"at": 3}},
            {"file": "somewhere/P004_T1_3D_F2_Audio.wav"},
            {"file": "somewhere/Violin_Phrase_3_Vl1.wav"},
            {"player": "Player 13 of the CNSM Dataset, violin"},
        ):
            with self.subTest(str(told_of)):
                self.assertTrue(kept_back(told_of))

    def test_everybody_else_is_free(self) -> None:
        self.assertEqual(kept_back(FREE), [])
        self.assertEqual(
            kept_back(
                {
                    "player": "first violin of the string quartet",
                    "file": "quartet/P001/Vl1.wav",
                    "song": "high-low",
                }
            ),
            [],
        )

    def test_a_list_that_is_not_there_is_no_empty_guard(self) -> None:
        (self.folder / "second_guard.json").unlink()
        with self.assertRaises((SystemExit, OSError)):
            kept_back(FREE)
        with self.assertRaises((SystemExit, OSError)):
            second_guard.guard()

    def test_a_player_counts_once_and_networks_are_set_side_by_side(self) -> None:
        def heard(paris: float) -> list[dict]:
            return [
                {
                    **one,
                    "heard": paris if one["place"].startswith("Paris") else 0.1,
                    HARD: None,
                    SOFT: None,
                }
                for one in GUARD
            ]

        shown = told({"one": heard(0.1), "other": heard(0.32)})
        self.assertIn(
            "| **the guard, each player once** | 11 | **10.0 ± 0.0** | **18.0 ±"
            " 3.3** |",
            shown,
        )
        self.assertIn("| the guard, each town once | 2 | 10.0 | 21.0 |", shown)
        self.assertIn("| other less one | +8.0 ± 3.3 (11) | 4 | 0 |", shown)

    def test_who_heard_only_the_first_violins_has_no_number_for_the_guard(self) -> None:
        shown = told({"old": [{**one, "heard": 0.2} for one in first_violins()]})
        self.assertIn("| **the guard, each player once** | 11 | - |", shown)
        self.assertIn(f"| {FIRST} | 7 | 20.0 ± 0.0 |", shown)
