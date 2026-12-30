from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from musetric_toolkit.stem_training.diagnostics.curve import (
    LOSSES,
    by_kept_point,
    by_thousands,
    same_examples,
)


class CurveTests(unittest.TestCase):

    def test_a_thousand_steps_are_one_mean_and_an_open_one_is_left_out(self) -> None:
        log = [
            {"step": step, **dict.fromkeys(LOSSES, step / 1000)}
            for step in range(50, 2300, 50)
        ]
        found = by_thousands(log)
        self.assertEqual(list(found), [1000, 2000])
        self.assertAlmostEqual(found[1000]["lead"], 0.525)

    def test_the_songs_are_counted_by_their_group(self) -> None:
        rows = [
            {
                "step": 1000,
                "group": "new singer, one voice",
                "db": {"instrumental": 10, "lead": 4},
            },
            {
                "step": 1000,
                "group": "known singer, one voice",
                "db": {"instrumental": 20, "lead": 8},
            },
            {"step": 1000, "group": "learned", "db": {"lead": 90}},
        ]
        self.assertEqual(
            by_kept_point(rows),
            {1000: {"instrumental, new singers": (10, 1), "lead": (6, 2)}},
        )

    def test_the_same_seed_is_seen_by_its_examples(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            runs = [pathlib.Path(folder) / name for name in "ab"]
            for run, songs in zip(runs, ("xyxy", "xyzz"), strict=True):
                run.mkdir()
                (run / "examples.jsonl").write_text(
                    "".join(
                        (
                            json.dumps({"step": step, "song": song}) + "\n"
                            for step, song in enumerate(songs)
                        )
                    ),
                    encoding="utf-8",
                )
            self.assertEqual(same_examples(*runs), 0.5)
            self.assertEqual(same_examples(*runs, first=2), 1.0)
