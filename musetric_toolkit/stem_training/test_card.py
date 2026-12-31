from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from musetric_toolkit.stem_training import card, curve_points, queue_runs


class CardTest(unittest.TestCase):
    def test_a_job_beside_a_training_leaves_two_and_a_half_gib_free(self) -> None:
        self.assertAlmostEqual(
            card.beside(3.0) - 3.0 - card.CONTEXT_GIB - card.GROWTH_GIB, 2.5
        )
        self.assertEqual(
            queue_runs.need_of({"name": "reading", "gib": 3.0}), card.beside(3.0)
        )
        self.assertEqual(queue_runs.need_of({"name": "training"}), queue_runs.RUN_GIB)

    def test_a_reading_waits_for_its_weights_and_the_queue_goes_on_past_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            rows = [
                {"name": "read-1000", "gib": 3.0, "after": str(folder / "weights")},
                {"name": "between", "gib": 3.0},
            ]
            (folder / "queue.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            self.assertEqual(queue_runs.next_entry(folder), rows[1])
            (folder / "weights").touch()
            with mock.patch.object(
                queue_runs, "promised_gib", lambda: queue_runs.PROMISED_GIB - 0.1
            ):
                self.assertEqual(queue_runs.next_entry(folder), rows[1])
            with (
                mock.patch.object(
                    queue_runs, "promised_gib", lambda: queue_runs.PROMISED_GIB
                ),
                mock.patch.object(queue_runs, "waited_for", lambda *_: (False, 1.0)),
            ):
                self.assertEqual(queue_runs.next_entry(folder), rows[0])
                queue_runs.run_entry(folder, rows[0])
                self.assertFalse((folder / "HOLD").exists())
                queue_runs.run_entry(folder, rows[1])
                self.assertTrue((folder / "HOLD").exists())

    def test_the_curve_waits_where_less_is_free(self) -> None:
        plenty = {name: {"free": 64.0, "ours": 0.0} for name in ("physical", "commit")}
        for free, ready in (
            (card.beside(curve_points.CARD_GIB), True),
            (card.beside(curve_points.CARD_GIB) - 0.1, False),
        ):
            with (
                mock.patch.object(curve_points, "free_gib", return_value=free),
                mock.patch.object(curve_points, "memory", lambda: plenty),
            ):
                self.assertEqual(curve_points.has_room(), ready)
