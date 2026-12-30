from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from musetric_toolkit.stem_training.asked import (
    ALL,
    LEAST_ASKED,
    SOFT,
    TOLD,
    counted,
    fault_of,
    lesson_of,
    share_at,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog


class Asked(unittest.TestCase):

    def test_only_examples_with_a_singer_and_a_noise_are_held_against_the_bar(self):
        rows = [
            {
                "kind": "voice",
                "of": ["a"],
                "noise": [["hiss", -31.0], ["hum", -45.0]],
                "asked": 0.5,
            },
            {
                "kind": "mix",
                "of": ["a", "horn"],
                "noise": [["hiss", -55.0]],
                "asked": 0.1,
            },
            {"kind": "voice", "of": ["a"], "noise": [], "asked": 0.9},
            {"kind": "voice", "of": ["a"], "noise": [["hiss", -31.0]], "asked": None},
            {"kind": "solo", "of": ["horn"], "noise": [["hiss", -25.0]], "asked": 0.8},
        ]
        told = counted(rows)
        self.assertEqual(
            told["asked"], {"mix": [0.1, 1], "solo": [0.8, 1], "voice": [0.5, 1]}
        )
        self.assertEqual(
            told["by the loudness of the noise"]["voice"], {"-40 to -30 dB": [0.5, 1]}
        )
        self.assertEqual(told["by what plays"]["horn"], [0.45, 2])
        self.assertEqual(
            told["asked of soft noises"], {"mix": 0.1, "solo": 0.0, "voice": 0.0}
        )
        self.assertEqual(counted(rows[2:3])["asked"], {})
        self.assertEqual(
            [share_at(told, "voice", level) for level in (-32.0, -42.0)]
            + [share_at(told, "mix", -52.0)],
            [0.5, None, 0.1],
        )

    def test_a_lesson_starts_only_after_its_own_count(self):
        with tempfile.TemporaryDirectory() as held:
            folder = Path(held)
            for name in ("clean", "noises"):
                (folder / name).write_text(name)
            plan = {
                "clean": str(folder / "clean"),
                "noises": str(folder / "noises"),
                "recipe": {"dealt": True, "under": {"voice": 0.5, "mix": 0.1}},
                "steps": 5,
                "seed": 1,
            }
            self.assertIn("nobody has counted", fault_of(folder, plan))

            def tell(shares):
                return (folder / TOLD).write_text(
                    json.dumps(
                        {
                            "lesson": lesson_of(plan),
                            ALL: {
                                kind: [share, 9]
                                for (what, kind), share in shares.items()
                                if what == ALL
                            },
                            SOFT: {
                                kind: share
                                for (what, kind), share in shares.items()
                                if what == SOFT
                            },
                        }
                    )
                )

            for shares, named in (
                (LEAST_ASKED, []),
                *(({**LEAST_ASKED, bar: 0.0}, [bar]) for bar in LEAST_ASKED),
                ({(ALL, "solo"): 1.0}, list(LEAST_ASKED)),
            ):
                tell(shares)
                self.assertEqual(
                    [
                        (what, kind)
                        for what, kind in LEAST_ASKED
                        if f"{kind}, {what}: " in fault_of(folder, plan)
                    ],
                    named,
                )
            tell(dict.fromkeys(LEAST_ASKED, 1.0))
            self.assertIn("another lesson", fault_of(folder, {**plan, "seed": 2}))
            (folder / "clean").write_text("a new list")
            self.assertIn("another lesson", fault_of(folder, plan))


if __name__ == "__main__":
    unittest.main()
