# ruff: noqa: PLR2004
from __future__ import annotations

import types
import unittest
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import FULL, Example, Recipe, decibels
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import made_examples
from musetric_toolkit.stem_training.train import Plan, Pool

setUpModule = use_catalog

if TYPE_CHECKING:
    from collections.abc import Iterator

BAND, STEPS = (STEMS.index("instrumental"), 100)


class StrangeBandsTests(unittest.TestCase):

    def songs(  # noqa: PLR0913
        self,
        share: float,
        names: tuple[str, ...] = ("dry_lead", "backing", "instrumental"),
        song: dict | None = None,
        steps: int = STEPS,
        softer: float = 0.0,
        chances: tuple[float, float] | None = None,
        **heavy,
    ) -> Iterator[Example]:
        examples = made_examples(
            names,
            {"song": "made", "dry": True, **(song or {})},
            Recipe(guests="round-22"),
        )
        draw = torch.Generator().manual_seed(7)
        examples.guests = [
            (
                f"guest-{number}",
                (0.05 * (number + 1) * torch.randn(2, 3 * RATE, generator=draw) * FULL)
                .round()
                .to(torch.int16),
            )
            for number in range(2)
        ]
        examples.guest_chances = chances and np.array(chances)
        examples.heavy = [(f"heavy {name}", wave) for name, wave in examples.guests]
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean(),
            config=types.SimpleNamespace(window=2 * RATE),
        )
        pool = Pool(
            examples,
            model,
            replace(
                Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1),
                placed=0.5,
                narrow_band=0.25,
                strange_bands=share,
                strange_softer=softer,
                **heavy,
            ),
        )
        for step in range(steps):
            pool.fill(step)
            yield pool.slots[0][0]

    def test_the_share_gets_a_strange_band_as_loud_as_its_own_and_all_else_stays(
        self,
    ) -> None:
        bands = Counter()
        for usual, strange in zip(self.songs(0.0), self.songs(0.2), strict=True):
            bands[strange.notes.get("band", "own")] += 1
            self.assertEqual({**usual.notes, "band": 0}, {**strange.notes, "band": 0})
            self.assertEqual(usual.stems.shape, strange.stems.shape)
            self.assertTrue(torch.equal(usual.weights, strange.weights))
            if "band" not in strange.notes:
                self.assertTrue(torch.equal(usual.stems, strange.stems))
                continue
            scale = float(
                usual.stems[0].float().norm() / strange.stems[0].float().norm()
            )
            torch.testing.assert_close(
                scale * strange.stems[:BAND].float(),
                usual.stems[:BAND].float(),
                rtol=0,
                atol=0.02,
            )
            own, other = (
                usual.stems[BAND].float(),
                scale * strange.stems[BAND].float(),
            )
            self.assertLess(
                abs(float((own * other).sum() / own.norm() / other.norm())), 0.1
            )
            if "band_width" not in strange.notes:
                self.assertAlmostEqual(float(other.norm() / own.norm()), 1, delta=0.02)
        self.assertAlmostEqual((STEPS - bands["own"]) / STEPS, 0.2, delta=0.1)
        self.assertGreater(min(bands["guest-0"], bands["guest-1"]), 4)

    def test_a_song_without_a_band_gets_none(self) -> None:
        for example in self.songs(1.0, ("dry_lead", "backing"), steps=5):
            self.assertNotIn("band", example.notes)
            self.assertEqual(float(example.stems[BAND].abs().max()), 0)

    def test_what_leaves_a_voice_for_the_band_goes_to_the_strange_band(self) -> None:
        song = {"away": {"dry_lead": {"instrumental": [[1.0, 2.0]]}}}
        for example in self.songs(1.0, song=song, steps=5):
            gone, there = (
                example.stems[0, :, int(begin * RATE) : int((begin + 0.6) * RATE)]
                .float()
                .norm()
                for begin in (1.2, 3.2)
            )
            self.assertLess(float(gone), 0.02 * float(there))
            self.assertTrue(example.notes["band"].startswith("guest"))

    def test_the_voices_stand_softer_beside_a_strange_band_and_nowhere_else(
        self,
    ) -> None:
        song, told = ({"away": {"backing": {"instrumental": [[1.0, 2.0]]}}}, [])
        for strange, soft in zip(
            self.songs(0.5, song=song, steps=30),
            self.songs(0.5, song=song, steps=30, softer=8.0),
            strict=True,
        ):
            self.assertEqual(
                strange.notes,
                {
                    name: note
                    for name, note in soft.notes.items()
                    if name != "softer_db"
                },
            )
            self.assertEqual("band" in strange.notes, "softer_db" in soft.notes)
            self.assertTrue(
                all(
                    (
                        torch.equal(power, soft.powers[name])
                        for name, power in strange.powers.items()
                    )
                )
            )
            if "softer_db" not in soft.notes:
                self.assertTrue(torch.equal(strange.stems, soft.stems))
                continue
            told.append(soft.notes["softer_db"])
            down, (old, new) = (
                decibels(-told[-1]),
                (example.stems.float() for example in (strange, soft)),
            )
            scale = float(old[0].norm() / new[0].norm()) * down
            torch.testing.assert_close(
                scale * new[:BAND], down * old[:BAND], rtol=0, atol=0.02
            )
            away = slice(int(1.2 * RATE), int(1.8 * RATE))
            loud = [
                float(
                    (scale * new[BAND, :, part] - down * old[BAND, :, part]).norm()
                    / old[BAND, :, part].norm()
                )
                for part in (away, slice(int(3.2 * RATE), int(3.8 * RATE)))
            ]
            self.assertAlmostEqual(loud[1], 1 - down, delta=0.02)
            self.assertLess(loud[0], 0.8 * loud[1] + 0.01)
        self.assertTrue(0 <= min(told) < 2 and 6 < max(told) <= 8)

    def test_a_band_is_drawn_by_its_chance(self) -> None:
        bands = Counter(
            example.notes["band"]
            for example in self.songs(1.0, steps=30, chances=(0.2, 0.8))
        )
        self.assertAlmostEqual(bands["guest-1"] / 30, 0.8, delta=0.2)

    def assert_same(self, one: Example, other: Example) -> None:
        self.assertTrue(
            torch.equal(one.stems, other.stems)
            and torch.equal(one.weights, other.weights)
        )
        self.assertEqual(one.powers.keys(), other.powers.keys())
        self.assertTrue(
            all(
                (
                    torch.equal(power, other.powers[name])
                    for name, power in one.powers.items()
                )
            )
        )

    def test_heavy_bands_alone_are_strange_bands_with_a_list_of_their_own(self) -> None:
        bands = 0
        for strange, heavy in zip(
            self.songs(0.5, steps=20, softer=8.0),
            self.songs(0.0, steps=20, heavy_bands=0.5, heavy_softer=8.0),
            strict=True,
        ):
            self.assert_same(strange, heavy)
            self.assertEqual(
                {**strange.notes, "band": strange.notes.get("band")},
                {
                    **heavy.notes,
                    "band": (
                        heavy.notes["band"].removeprefix("heavy ")
                        if "band" in heavy.notes
                        else None
                    ),
                },
            )
            bands += "band" in heavy.notes
        self.assertTrue(5 <= bands <= 15)

    def test_both_kinds_have_their_own_share_gain_and_first_step(self) -> None:
        steps, kinds = (60, Counter())
        still, alone = (
            self.songs(0.0, steps=steps),
            self.songs(0.0, steps=steps, heavy_bands=0.3, heavy_softer=8.0),
        )
        both = self.songs(
            0.3,
            steps=steps,
            strange_from=20,
            heavy_bands=0.3,
            heavy_softer=8.0,
            heavy_from=40,
        )
        for step, (usual, heavy, example) in enumerate(
            zip(still, alone, both, strict=True)
        ):
            kind = example.notes.get("band", "own").split("-")[0].split()[0]
            kinds[kind, step // 20] += 1
            self.assertEqual("softer_db" in example.notes, kind == "heavy")
            if step >= 40:
                self.assertEqual(kind == "heavy", "band" in heavy.notes)
            if kind != "guest":
                self.assert_same(example, heavy if kind == "heavy" else usual)
                self.assertEqual(
                    example.notes, (heavy if kind == "heavy" else usual).notes
                )
        self.assertEqual({kind for kind, third in kinds if third == 0}, {"own"})
        self.assertEqual(
            {kind for kind, third in kinds if third == 1}, {"own", "guest"}
        )
        self.assertEqual(
            {kind for kind, third in kinds if third == 2}, {"own", "guest", "heavy"}
        )


if __name__ == "__main__":
    unittest.main()
