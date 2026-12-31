import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from musetric_toolkit.stem_sources import locations
from musetric_toolkit.stem_sources.rounds import steady_noises

SETTINGS = {"halves_by_hand": {"Ann": "testing"}, "without_a_singer": "Bo"}


def outside(author: str, **said: str) -> dict:
    file = "a.wav"
    words = {"author": author, "thing": "", "licence": "", "page": ""}
    picked = [{"file": file, "sha256": "", "from": 0, "to": 9}]
    name = hashlib.sha1(file.encode(), usedforsecurity=False).hexdigest()[:4]
    looked = {name: {"noise": "pedal", "keep": [[1, 8]], **said}}
    return steady_noises.from_outside(picked, looked, {file: words}, {})[0][0]


class SteadyNoises(unittest.TestCase):
    @patch.object(steady_noises, "SETTINGS", SETTINGS)
    def test_a_side_that_was_given_stands_before_the_draw(self) -> None:
        with patch.object(steady_noises, "HELD_BACK", 10**80):
            self.assertEqual(outside("Cy")["half"], "learning")
            self.assertEqual(outside("Ann")["half"], "testing")
        self.assertEqual(outside("Ann", half="learning")["half"], "learning")

    @patch.object(steady_noises, "SETTINGS", SETTINGS)
    def test_a_rest_without_a_singer_goes_to_the_person_of_the_project(self) -> None:
        row = {"song": "s", "track": "t", "file": "a", "sha256": "", "half": "testing"}
        rows = [
            {**row, "track": track, "singer": singer, "from": 0, "to": 2}
            for track, singer in (("t", "Ann"), ("u", None))
        ]
        listed = {"pieces": rows, "tested_with": []}
        left = {"left_out": [], "left_out_of_the_test": []}
        taken, _ = steady_noises.from_our_songs({**listed, **left}, {})
        self.assertEqual([one["person"] for one in taken], ["Ann", "Bo"])

    def test_nobody_is_placed_without_the_list_of_the_project(self) -> None:
        with patch.object(locations, "STEM_PROJECT", Path("nowhere")):
            missing = locations.catalog("rounds", "steady_noises", "the halves")
        with (
            patch.object(steady_noises, "SETTINGS", missing),
            self.assertRaisesRegex(
                SystemExit, "steady_noises.settings.json is missing"
            ),
        ):
            steady_noises.half_of("Ann")


if __name__ == "__main__":
    unittest.main()
