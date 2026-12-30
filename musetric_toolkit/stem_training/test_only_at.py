# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from collections import Counter
from unittest import mock

import torch

from musetric_toolkit.stem_training import train
from musetric_toolkit.stem_training.examples import Example, level_of
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import DEMANDS, demand_parts
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.train import (
    Plan,
    Pool,
    Run,
    SameWindows,
    options,
    planned,
)

setUpModule = use_catalog

WINDOW, LENGTH = (RATE // 10, RATE)
SECONDS = {
    "one": [0.0, 0.25, 0.5, 0.9],
    "two": [0.1, 0.3],
    "three": [0.2, 0.4, 0.6],
    "four": [0.0, 0.5, 0.7],
    "five": [0.05, 0.15, 0.35, 0.8],
}
A_ROUND, STEPS = (4, 60)


class MadeExamples:

    def __init__(self, skipped: list[tuple[int, int]] | None = None) -> None:
        dice = torch.Generator().manual_seed(1)
        self.songs = [{"song": name} for name in SECONDS]
        self.device, self.skipped = (torch.device("cpu"), skipped or [])
        self.stems = [
            torch.randn(len(STEMS), 2, LENGTH, generator=dice) * 0.05 * (index + 1)
            for index in range(len(SECONDS))
        ]

    def plain(self, index: int, *_) -> Example:
        return Example(
            self.songs[index]["song"],
            self.stems[index].clone(),
            torch.full((len(DEMANDS),), index + 1.0),
            {},
            False,
            skipped=self.skipped,
        )


class OnlyAtTests(unittest.TestCase):

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        self.model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.square().mean()[None],
            config=types.SimpleNamespace(window=WINDOW),
        )

    def plan(
        self,
        *more: str,
        seconds: dict | None = None,
        songs: tuple[str, ...] = (*SECONDS, "other"),
    ) -> Plan:
        (self.folder / "songs.json").write_text(
            json.dumps([{"song": name} for name in songs]), encoding="utf-8"
        )
        (self.folder / "at.json").write_text(
            json.dumps(seconds or SECONDS), encoding="utf-8"
        )
        with mock.patch.object(train, "SONGS", self.folder / "songs.json"):
            return planned(
                options().parse_args(
                    [
                        str(self.folder / "run"),
                        "--plain",
                        "--only-at",
                        str(self.folder / "at.json"),
                        *more,
                    ]
                )
            )

    def windows(self, *more: str, **changes) -> SameWindows:
        return SameWindows(MadeExamples(**changes), self.model, self.plan(*more))

    def test_every_window_comes_once_a_round_and_never_two_of_a_song_in_a_step(
        self,
    ) -> None:
        pool = self.windows()
        steps = [pool.fill(step)["windows"] for step in range(STEPS)]
        self.assertTrue(all(len({name for name, _ in step}) == 4 for step in steps))
        wanted = {
            (name, round(second * RATE))
            for name, seconds in SECONDS.items()
            for second in seconds
        }
        for start in range(0, STEPS, A_ROUND):
            self.assertEqual(
                {one for step in steps[start : start + A_ROUND] for one in step}, wanted
            )
        self.assertEqual(
            set(Counter(one for step in steps for one in step).values()),
            {STEPS // A_ROUND},
        )
        self.assertGreater(len({frozenset(step) for step in steps}), 15)

    def test_the_order_is_that_of_the_seed_and_of_the_step_alone(self) -> None:
        one, other = (self.windows(), self.windows())
        other.resume(37)
        self.assertEqual(
            [one.at(step) for step in range(STEPS)][37:],
            [other.at(step) for step in range(37, STEPS)],
        )
        self.assertNotEqual(
            [one.at(step) for step in range(STEPS)],
            [self.windows("--seed", "2").at(step) for step in range(STEPS)],
        )

    def test_a_window_is_what_the_pool_of_whole_songs_would_have_given(self) -> None:
        examples = MadeExamples()
        pool, same = (
            Pool(
                examples,
                self.model,
                Plan(1, [], True, 8, 1, 4, len(SECONDS), 0.0001, 1, 3, 1),
            ),
            self.windows(),
        )
        for step in range(len(SECONDS)):
            pool.fill(step)
        for step in range(A_ROUND):
            stems, levels, starts, weights, free, noise = same.batch(step)
            self.assertIsNone(noise)
            for place, (name, start) in enumerate(same.fill(step)["windows"]):
                example, level = pool.slots[list(SECONDS).index(name)]
                self.assertTrue(
                    torch.equal(
                        stems[place],
                        example.stems[:, :, start : start + WINDOW].float(),
                    )
                )
                self.assertTrue(torch.equal(levels[place], level))
                self.assertTrue(torch.equal(weights[place], example.weights))
                self.assertEqual(
                    (float(starts[place]), bool(free[place])), (start, False)
                )

    def test_what_is_kept_beside_the_weights_is_the_sound_before_its_scaling(
        self,
    ) -> None:
        examples = MadeExamples()
        told = SameWindows(examples, self.model, self.plan()).told()
        self.assertEqual(told["stems"].dtype, torch.float32)
        for place, (name, start) in enumerate(told["rows"]):
            song = list(SECONDS).index(name)
            self.assertTrue(
                torch.equal(
                    told["stems"][place],
                    examples.stems[song][:, :, start : start + WINDOW],
                )
            )
            self.assertTrue(
                torch.equal(told["loudness"][place], level_of(examples.plain(song)))
            )
        self.assertTrue(torch.equal(told["mixture"], told["stems"].sum(1)))

    def test_the_songs_of_the_run_are_those_of_the_list(self) -> None:
        plan = self.plan()
        self.assertEqual(plan.songs, list(SECONDS))
        self.assertEqual(plan, self.plan("--songs", ",".join(SECONDS)))
        self.assertRaisesRegex(
            SystemExit,
            "names the songs",
            self.plan,
            "--songs",
            "one,two,three,four,other",
        )
        self.assertRaisesRegex(SystemExit, "not in", self.plan, songs=("one", "two"))
        (self.folder / "at.json").write_text("{}", encoding="utf-8")
        self.assertRaisesRegex(
            SystemExit, "is not the list", SameWindows, MadeExamples(), self.model, plan
        )

    def test_demands_of_nothing_leave_the_others_and_a_step_that_counts(self) -> None:
        nothing = json.dumps({name: 0 for name in DEMANDS if name != "instrumental"})
        small = json.dumps(
            {"voiceless": 4, "whose": True, "together": 16, "depth": 1, "song_depth": 1}
        )
        plan = self.plan(
            "--width",
            "8",
            "--heads",
            "1",
            "--demands",
            nothing,
            "--shape",
            small,
            "--optimiser",
            "muon",
        )
        run = Run(self.folder, plan, torch.device("cpu"))
        self.model = run.model
        length = run.model.config.window
        stems = torch.randn(1, len(STEMS), 2, length) * 0.1
        before = {name: value.clone() for name, value in run.model.state_dict().items()}
        errors, _, size = run.update(
            stems,
            run.model.song_levels(stems[0].sum(0))[None],
            torch.zeros(1),
            torch.ones(1, len(DEMANDS)),
            torch.zeros(1, dtype=torch.bool),
            None,
            demand_parts(STEMS),
        )
        self.assertTrue(
            torch.isfinite(size) and size > 0 and torch.isfinite(errors).all()
        )
        moved = {
            name.split(".")[0]
            for name, value in run.model.state_dict().items()
            if not torch.equal(value, before[name])
        }
        self.assertIn("head", moved)
        self.assertFalse(
            {name for name in moved if "whose" in name or "together" in name}
        )


if __name__ == "__main__":
    unittest.main()
