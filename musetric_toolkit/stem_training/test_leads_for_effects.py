from __future__ import annotations

import unittest

from musetric_toolkit.stem_training.leads_for_effects import sieved


def song(name: str, **marks) -> dict:
    return {"song": name, "stems": {"dry_lead": {}, "instrumental": {}}, **marks}


class LeadsForEffectsTests(unittest.TestCase):

    def test_the_dry_stay_and_the_others_pass_the_middle_dry_lead(self) -> None:
        songs = [
            song("slow dry", dry=True),
            song("dry", dry=True),
            song("dry with a return", dry=True, rooms=[{}]),
            song("steep"),
            song("slow"),
            song("steep with a tail"),
            song("wet", wet=True),
            song("with a return", rooms=[{}]),
            {"song": "heap", "stems": {"voices": {}, "instrumental": {}}},
        ]
        falls = {
            "slow dry": 20.0,
            "dry": 30.0,
            "dry with a return": 40.0,
            "steep": 30.0,
            "slow": 29.9,
            "steep with a tail": 45.0,
        }
        stay, go, line = sieved(songs, falls, {"steep with a tail": "seen"})
        self.assertEqual(line, 30.0)
        self.assertEqual([row["song"] for row in stay], ["slow dry", "dry", "steep"])
        self.assertEqual(
            {row["song"]: row["why"] for row in go},
            {
                "slow": "falls more slowly than the middle dry lead",
                "steep with a tail": "seen",
            },
        )


if __name__ == "__main__":
    unittest.main()
