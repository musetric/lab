from __future__ import annotations

import itertools
import types
import unittest
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import Example, level_of
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import DEMANDS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import made_examples
from musetric_toolkit.stem_training.train import Plan, Pool, rounds

setUpModule = use_catalog

WINDOW, LENGTH, STEPS = (50, 400, 300)
PLAN = Plan(1, [], True, 8, 1, 4, 6, 0.0001, 1, 3, 1, different=True)
SINGERS = (
    [{"one"}] * 5
    + [{"two"}] * 3
    + [{"one", "two"}]
    + [{str(number)} for number in range(31)]
)


class MadeExamples:

    def __init__(self) -> None:
        self.songs = [
            {"song": str(number), "heard": {"voices": sorted(singers)}}
            for number, singers in enumerate(SINGERS)
        ]
        self.device = torch.device("cpu")

    def plain(self, index: int, *_) -> Example:
        return Example(
            str(index),
            torch.ones(len(STEMS), 2, LENGTH),
            torch.zeros(len(DEMANDS)),
            {},
            False,
        )

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return int(draw.integers(LENGTH - window))


class DifferentSongsTests(unittest.TestCase):

    def pool(self, **changes) -> Pool:
        examples = MadeExamples()
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean()[None],
            config=types.SimpleNamespace(window=WINDOW),
        )
        return Pool(examples, model, replace(PLAN, **changes))

    def steps(self, pool: Pool, first: int = 0) -> list[tuple[str, list[str]]]:
        told, taken = ([], [])
        pool.examples.window_start = lambda example, window, draw: taken.append(
            example.song
        ) or MadeExamples.window_start(pool.examples, example, window, draw)
        pool.resume(first)
        for step in range(first, STEPS):
            taken.clear()
            told.append((pool.fill(step)["song"], pool.batch(step) and list(taken)))
        return told

    def test_every_window_of_a_step_comes_from_another_song_and_almost_always_from_another_singer(  # noqa: E501
        self,
    ) -> None:
        told, alike = (self.steps(self.pool()), 0)
        for _, chosen in told:
            self.assertEqual(len(set(chosen)), PLAN.batch)
            alike += any(
                (
                    SINGERS[int(one)] & SINGERS[int(other)]
                    for one, other in itertools.combinations(chosen, 2)
                )
            )
        self.assertLess(alike / STEPS, 0.1)
        self.assertEqual(
            {len(set(chosen)) for _, chosen in self.steps(self.pool(batch=6))}, {6}
        )

    def test_every_song_comes_once_a_round_in_another_order_each_time_and_by_the_seed(
        self,
    ) -> None:
        songs = [song for song, _ in self.steps(self.pool())]
        turns = [
            songs[start : start + len(SINGERS)]
            for start in range(0, STEPS - len(SINGERS) + 1, len(SINGERS))
        ]
        self.assertEqual(
            {tuple(sorted(turn)) for turn in turns},
            {tuple(sorted(map(str, range(len(SINGERS)))))},
        )
        self.assertEqual(len(set(map(tuple, turns))), len(turns))
        self.assertEqual(songs, [song for song, _ in self.steps(self.pool())])
        self.assertNotEqual(songs, [song for song, _ in self.steps(self.pool(seed=2))])

    def test_a_run_that_goes_on_has_the_steps_it_would_have_had(self) -> None:
        self.assertEqual(self.steps(self.pool(), 137), self.steps(self.pool())[137:])

    def test_no_singer_and_no_song_returns_within_the_pool_while_others_are_left(
        self,
    ) -> None:
        order = list(
            itertools.islice(
                rounds(SINGERS, 6, np.random.default_rng(1)), 40 * len(SINGERS)
            )
        )
        close = 0
        for place in range(5, len(order)):
            six = order[place - 5 : place + 1]
            self.assertEqual(len(set(six)), 6)
            if any(SINGERS[order[place]] & SINGERS[other] for other in six[:5]):
                close += 1
                turn = place - place % len(SINGERS)
                left = set(range(len(SINGERS))) - set(order[turn:place])
                self.assertTrue(
                    all(
                        SINGERS[one]
                        & set().union(*(SINGERS[other] for other in six[:5]))
                        for one in left
                    )
                )
        self.assertLess(close / len(order), 0.05)
        first = Counter(order[:: len(SINGERS)])
        self.assertGreater(len(first), 15)

    def test_without_it_the_songs_come_in_the_order_of_the_list(self) -> None:
        self.assertEqual(
            [song for song, _ in self.steps(self.pool(different=False))],
            [str(step % len(SINGERS)) for step in range(STEPS)],
        )


class SkippedPlacesTests(unittest.TestCase):

    def filled(self, loud: float, **song) -> tuple[Example, torch.Tensor]:
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"),
            {"song": "made", "dry": True, **song},
        )
        for wave in examples.audio[0].values():
            wave[:, 2 * RATE : 3 * RATE] = (
                (wave[:, 2 * RATE : 3 * RATE].float() * loud)
                .round()
                .clamp(-32767, 32767)
                .to(wave.dtype)
            )
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.clone(),
            config=types.SimpleNamespace(window=RATE),
        )
        pool = Pool(
            examples, model, replace(PLAN, different=False, placed=1.0, narrow_band=1.0)
        )
        pool.fill(0)
        return pool.slots[0]

    def test_what_a_skipped_place_holds_changes_nothing(self) -> None:
        (quiet, seen), (loud, seen_too) = (
            self.filled(gain, skipped=[[2.0, 3.0]]) for gain in (0.1, 3.0)
        )
        self.assertTrue(torch.equal(seen, seen_too))
        self.assertTrue(torch.equal(quiet.stems, loud.stems))
        self.assertTrue(
            all(
                (
                    torch.equal(power, loud.powers[name])
                    for name, power in quiet.powers.items()
                )
            )
        )
        self.assertEqual(float(seen[:, 2 * RATE : 3 * RATE].abs().max()), 0)
        self.assertFalse(torch.equal(*(self.filled(gain)[1] for gain in (0.1, 3.0))))

    def test_the_loudness_is_that_of_the_rest(self) -> None:
        example, seen = self.filled(1.0, skipped=[[2.0, 3.0]])
        rest = torch.cat((seen[:, : 2 * RATE], seen[:, 3 * RATE :]), 1)
        self.assertAlmostEqual(float(rest.square().mean()), 1, delta=0.001)
        self.assertAlmostEqual(
            float(
                level_of(
                    Example(
                        "made",
                        torch.full((5, 2, 100), 0.2),
                        example.weights,
                        {},
                        skipped=[(10, 60), (40, 90), (95, 120)],
                    )
                )
            ),
            1.0,
            delta=0.0001,
        )


if __name__ == "__main__":
    unittest.main()
