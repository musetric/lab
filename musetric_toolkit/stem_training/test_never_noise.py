from __future__ import annotations

import json
import unittest

from musetric_toolkit.stem_training import never_noise
from musetric_toolkit.stem_training.never_noise import (
    LEAST_S,
    refuse_never,
    without_never,
)
from musetric_toolkit.stem_training.noise_lesson import LEARNING, TESTING, SteadyNoises
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

PLACE = [
    {
        "song": "example",
        "track": "dry_lead",
        "file": "round-3/stems/example/dry_lead.flac",
        "pieces": [[4.0, 5.0], [7.8, 8.4]],
        "why": "moved by hand",
    }
]
ROW = {
    "noise": "somebody: example dry_lead",
    "file": "round-3/stems/example/dry_lead.flac",
    "from": 2.0,
    "to": 8.0,
}


class NeverNoise(unittest.TestCase):

    def test_the_seconds_of_the_list_are_left_out_and_the_rest_stays(self):
        left = without_never([ROW, {**ROW, "from": 10.0, "to": 12.0}], PLACE)
        self.assertEqual(
            [(row["from"], row["to"]) for row in left],
            [(2.0, 4.0), (5.0, 7.8), (10.0, 12.0)],
        )
        refuse_never(left, PLACE)

    def test_a_scrap_beside_such_a_place_is_dropped(self):
        self.assertEqual(
            without_never([{**ROW, "from": 4.0 - LEAST_S / 2, "to": 5.0}], PLACE), []
        )

    def test_the_lesson_refuses_a_list_with_such_a_place(self):
        first = json.loads(never_noise.PLACES.read_text(encoding="utf-8"))[0]
        start, end = first["pieces"][0]
        for half in (LEARNING, TESTING):
            with self.assertRaisesRegex(SystemExit, "never teaches noise"):
                SteadyNoises(
                    [
                        {
                            "noise": f"somebody: {first['song']} {first['track']}",
                            "file": first["file"],
                            "person": "somebody",
                            "kind": "hiss",
                            "half": half,
                            "from": start - 1,
                            "to": end + 1,
                        }
                    ],
                    LEARNING,
                )

    def test_every_place_says_why_and_is_a_stretch_of_time(self):
        for place in json.loads(never_noise.PLACES.read_text(encoding="utf-8")):
            self.assertTrue(place["why"])
            self.assertTrue(all((0 <= first < last for first, last in place["pieces"])))


if __name__ == "__main__":
    unittest.main()
