# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from musetric_toolkit.stem_training.examples import FULL, Example, Recipe, decibels
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import made_examples
from musetric_toolkit.stem_training.train import (
    Plan,
    Pool,
    options,
    pinned_list,
    planned,
)

setUpModule = use_catalog

if TYPE_CHECKING:
    from collections.abc import Iterator

BAND, STEPS = (STEMS.index("instrumental"), 60)
PLAIN = Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1, placed=0.5, narrow_band=0.25)


class SofterVoicesTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)

    def pool(
        self,
        names: tuple[str, ...] = ("dry_lead", "backing", "instrumental"),
        **changes,
    ) -> Pool:
        examples = made_examples(
            names, {"song": "made", "dry": True}, Recipe(guests="round-22")
        )
        draw = torch.Generator().manual_seed(7)
        examples.guests = [
            (
                "guest",
                (0.05 * torch.randn(2, 3 * RATE, generator=draw) * FULL)
                .round()
                .to(torch.int16),
            )
        ]
        examples.guest_chances = None
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean()[None],
            config=types.SimpleNamespace(window=2 * RATE),
        )
        return Pool(examples, model, replace(PLAIN, **changes))

    def songs(self, steps: int = STEPS, **changes) -> Iterator[Example]:
        pool = self.pool(**changes)
        for step in range(steps):
            pool.fill(step)
            yield pool.slots[0][0]

    def test_the_share_has_all_its_voices_softer_by_one_gain_and_all_else_stays(
        self,
    ) -> None:
        told = []
        for usual, soft in zip(
            self.songs(strange_bands=0.2),
            self.songs(strange_bands=0.2, softer_voices=0.5, softer_by=12.0),
            strict=True,
        ):
            self.assertEqual(
                usual.notes,
                {
                    name: note
                    for name, note in soft.notes.items()
                    if name != "softer_db"
                },
            )
            self.assertTrue(torch.equal(usual.weights, soft.weights))
            if "softer_db" not in soft.notes:
                self.assertTrue(torch.equal(usual.stems, soft.stems))
                continue
            told.append(soft.notes["softer_db"])
            old, new = (usual.stems.float(), soft.stems.float())
            scale = float(old[BAND].norm() / new[BAND].norm())
            torch.testing.assert_close(scale * new[BAND], old[BAND], rtol=0, atol=0.02)
            torch.testing.assert_close(
                scale * decibels(told[-1]) * new[:BAND], old[:BAND], rtol=0, atol=0.03
            )
        self.assertAlmostEqual(len(told) / STEPS, 0.5, delta=0.2)
        self.assertTrue(0 <= min(told) < 3 and 9 < max(told) <= 12)

    def test_the_windows_and_the_effects_are_those_of_the_unchanged_song(self) -> None:
        listed = self.folder / "made.json"
        listed.write_text(json.dumps([{"song": "made"}]), encoding="utf-8")
        effects = {"effects": 0.5, "effects_over": pinned_list(listed)}
        usual, soft = (
            self.pool(**effects),
            self.pool(softer_voices=1.0, softer_by=12.0, **effects),
        )
        for step in range(12):
            before, after = (usual.fill(step), soft.fill(step))
            self.assertGreaterEqual(after.pop("softer_db"), 0)
            self.assertEqual(before, after)
            self.assertTrue(torch.equal(usual.batch(step)[2], soft.batch(step)[2]))

    def test_over_a_strange_band_one_gain_counts_and_not_two(self) -> None:
        strange = {"strange_bands": 1.0, "strange_softer": 3.0}
        for one, both in zip(
            self.songs(12, **strange),
            self.songs(12, softer_voices=0.5, softer_by=12.0, **strange),
            strict=True,
        ):
            old, new = (one.stems.float(), both.stems.float())
            ratio = (
                old[0].norm() / old[BAND].norm() / (new[0].norm() / new[BAND].norm())
            )
            self.assertAlmostEqual(
                float(20 * torch.log10(ratio)),
                both.notes["softer_db"] - one.notes["softer_db"],
                delta=0.1,
            )

    def test_a_song_without_a_band_stays(self) -> None:
        for example in self.songs(
            5, names=("dry_lead", "backing"), softer_voices=1.0, softer_by=12.0
        ):
            self.assertNotIn("softer_db", example.notes)

    def test_a_chance_needs_a_gain_and_songs_as_they_are(self) -> None:

        def plan_of(*given: str) -> Plan:
            return planned(options().parse_args([str(self.folder / "run"), *given]))

        plan = plan_of("--plain", "--softer-voices", "0.5", "--softer-by", "12")
        self.assertEqual((plan.softer_voices, plan.softer_by), (0.5, 12.0))
        for given in (
            ("--plain", "--softer-voices", "0.5"),
            ("--plain", "--softer-by", "12"),
            ("--softer-voices", "0.5", "--softer-by", "12"),
        ):
            with self.assertRaisesRegex(SystemExit, "go together and with --plain"):
                plan_of(*given)
        with self.assertRaisesRegex(SystemExit, "a chance from 0 to 1"):
            plan_of("--plain", "--softer-voices", "1.5", "--softer-by", "12")


if __name__ == "__main__":
    unittest.main()
