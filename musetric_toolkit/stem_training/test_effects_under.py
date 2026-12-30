from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from musetric_toolkit.stem_training.examples import Example, Recipe
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import DEMANDS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import made_examples
from musetric_toolkit.stem_training.train import (
    Plan,
    Pool,
    options,
    pinned_list,
    planned,
    under_effects,
)

setUpModule = use_catalog

if TYPE_CHECKING:
    from collections.abc import Iterator

LEAD, FX, BACKING, BAND = (
    STEMS.index(name) for name in ("dry_lead", "fx", "backing", "instrumental")
)
STEPS = 40


class EffectsUnderTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)
        self.over = self.listed("made")

    def listed(self, *names: str) -> pathlib.Path:
        path = self.folder / f"{'-'.join(names)}.json"
        path.write_text(
            json.dumps([{"song": name} for name in names]), encoding="utf-8"
        )
        return path

    def pool(
        self,
        share: float,
        over: pathlib.Path | None = None,
        song: dict | None = None,
        **recipe,
    ) -> Pool:
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"),
            {"song": "made", "dry": True, **(song or {})},
            Recipe(**recipe),
        )
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean(),
            config=types.SimpleNamespace(window=2 * RATE),
        )
        plan = Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1)
        return Pool(
            examples,
            model,
            replace(
                plan,
                placed=0.5,
                narrow_band=0.25,
                effects=share,
                effects_over=pinned_list(over or self.over),
            ),
        )

    def songs(self, *args, **more) -> Iterator[Example]:
        pool = self.pool(*args, **more)
        for step in range(STEPS):
            pool.fill(step)
            yield pool.slots[0][0]

    def asked(self, example: Example) -> dict[str, float]:
        return {
            name: float(weight)
            for name, weight in zip(DEMANDS, example.weights, strict=False)
            if weight
        }

    def test_the_share_gets_an_effect_of_its_lead_and_all_else_stays(self) -> None:
        wet, echoed = (0, 0)
        for usual, example in zip(self.songs(0.0), self.songs(0.5), strict=True):
            told = {
                name: note
                for name, note in example.notes.items()
                if not name.startswith("effect")
            }
            self.assertEqual(usual.notes, told)
            self.assertEqual(usual.stems.shape, example.stems.shape)
            self.assertEqual(self.asked(usual), self.asked(example))
            self.assertTrue(
                all(
                    (
                        torch.equal(power, example.powers[name])
                        for name, power in usual.powers.items()
                    )
                )
            )
            if "effect" not in example.notes:
                self.assertTrue(torch.equal(usual.stems, example.stems))
                self.assertEqual(float(example.stems[FX].abs().max()), 0)
                continue
            wet += 1
            old, new = (usual.stems.float(), example.stems.float())
            scale = float(old[LEAD].norm() / new[LEAD].norm())
            torch.testing.assert_close(scale * new[LEAD], old[LEAD], rtol=0, atol=0.02)
            torch.testing.assert_close(scale * new[BAND], old[BAND], rtol=0, atol=0.02)
            if "dry_lead" not in example.notes.get("placed", {}):
                self.assertAlmostEqual(
                    float(20 * torch.log10(new[FX].norm() / new[LEAD].norm())),
                    example.notes["effect_db"] - 3,
                    delta=1.0,
                )
            if "effect_on" in example.notes:
                echoed += 1
                self.assertGreater(
                    float(
                        (scale * new[BACKING] - old[BACKING]).norm()
                        / old[BACKING].norm()
                    ),
                    0.03,
                )
            else:
                torch.testing.assert_close(
                    scale * new[BACKING], old[BACKING], rtol=0, atol=0.02
                )
        self.assertAlmostEqual(wet / STEPS, 0.5, delta=0.2)
        self.assertAlmostEqual(echoed / wet, 0.5, delta=0.3)

    def test_an_effect_is_the_lead_that_the_song_has_after_a_pause(self) -> None:
        for example in self.songs(
            1.0, reverbs=False, effect_db=(0.0, 0.0), effect_on_others=0.0
        ):
            lead, fx, delay = (
                example.stems[LEAD].float().sum(0),
                example.stems[FX].float().sum(0),
                example.notes["effect"]["delay"],
            )
            size = 2 * len(lead)
            alike = torch.fft.irfft(
                torch.fft.rfft(fx, n=size) * torch.fft.rfft(lead, n=size).conj(), n=size
            )
            self.assertAlmostEqual(
                int(alike.abs().argmax()) / RATE, delay["pause"], delta=0.002
            )

    def test_an_unmarked_lead_is_asked_apart_only_with_an_effect(self) -> None:
        kinds = set()
        for example in self.songs(0.5, song={"dry": False}):
            asked = self.asked(example)
            self.assertEqual(
                "effect" in example.notes, "lead" in asked and "fx" in asked
            )
            self.assertEqual(
                "effect" not in example.notes,
                "lead+fx" in asked and "lead" not in asked,
            )
            kinds.add("effect" in example.notes)
        self.assertEqual(kinds, {True, False})

    def test_a_song_that_is_not_on_the_list_gets_none(self) -> None:
        for usual, example in zip(
            self.songs(0.0), self.songs(1.0, self.listed("other")), strict=True
        ):
            self.assertTrue(
                torch.equal(usual.stems, example.stems) and usual.notes == example.notes
            )

    def test_a_lead_with_an_effect_of_its_own_has_no_place_on_the_list(self) -> None:
        plan = Plan(
            1,
            [],
            True,
            8,
            1,
            4,
            1,
            0.0001,
            1,
            3,
            1,
            effects=0.5,
            effects_over=pinned_list(self.over),
        )
        stems = {"dry_lead": {}, "instrumental": {}}
        self.assertEqual(
            under_effects(
                plan,
                [
                    {"song": "made", "stems": stems},
                    {"song": "other", "stems": stems, "wet": True},
                ],
            ),
            {"made"},
        )
        for wrong in (
            {"wet": True},
            {"rooms": [{}]},
            {"stems": {"voices": {}, "instrumental": {}}},
        ):
            with self.assertRaisesRegex(SystemExit, "in made$"):
                under_effects(plan, [{"song": "made", "stems": stems, **wrong}])

    def test_a_chance_needs_a_list_and_songs_as_they_are(self) -> None:

        def plan_of(*given: str) -> Plan:
            return planned(options().parse_args([str(self.folder / "run"), *given]))

        plan = plan_of("--plain", "--effects", "0.5", "--effects-over", str(self.over))
        self.assertEqual(
            (plan.effects, plan.effects_over), (0.5, pinned_list(self.over))
        )
        for given in (
            ("--plain", "--effects", "0.5"),
            ("--plain", "--effects-over", str(self.over)),
            ("--effects", "0.5", "--effects-over", str(self.over)),
        ):
            with self.assertRaisesRegex(SystemExit, "go together and with --plain"):
                plan_of(*given)
        with self.assertRaisesRegex(SystemExit, "a chance from 0 to 1"):
            plan_of("--plain", "--effects", "1.5", "--effects-over", str(self.over))


if __name__ == "__main__":
    unittest.main()
