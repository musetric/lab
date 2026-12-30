from __future__ import annotations

import types
import unittest
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training.examples import FULL, MOMENT, Recipe
from musetric_toolkit.stem_training.held import held_moments
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import SECONDS, made_examples
from musetric_toolkit.stem_training.train import Plan, Pool

setUpModule = use_catalog

WINDOW = 2 * RATE


def sliding(
    seconds: float, low: float = 300.0, high: float = 900.0, turns: float = 2.0
) -> torch.Tensor:
    time = torch.arange(int(seconds * RATE)) / RATE
    hertz = low + (high - low) * (0.5 + 0.5 * torch.sin(2 * torch.pi * turns * time))
    return 0.2 * torch.sin(2 * torch.pi * hertz.cumsum(0) / RATE).expand(2, -1)


def with_tone(
    wave: torch.Tensor,
    begin: float,
    end: float,
    hertz: float = 440.0,
    loud: float = 0.2,
) -> torch.Tensor:
    wave, first, last = (wave.clone(), int(begin * RATE), int(end * RATE))
    wave[:, first:last] = loud * torch.sin(
        2 * torch.pi * hertz * torch.arange(last - first) / RATE
    )
    return wave


class HeldWindowsTests(unittest.TestCase):

    def test_a_tone_counts_from_one_second_on_and_only_where_it_stands(self) -> None:
        quiet, loud = held_moments([with_tone(sliding(12), 5, 7)], MOMENT)
        self.assertTrue(set(range(52, 68)) <= set(loud) <= set(range(48, 72)), loud)
        self.assertEqual(quiet, [])
        for wave in (
            with_tone(sliding(12), 5, 5.6),
            sliding(12),
            torch.zeros(2, 12 * RATE),
        ):
            self.assertEqual(held_moments([wave], MOMENT), ([], []))

    def test_a_tone_is_quiet_beside_the_loudest_of_all_voices_and_a_louder_one_hides_it(
        self,
    ) -> None:
        silent = torch.zeros(2, 12 * RATE)
        lead, backing = (
            with_tone(sliding(12), 8, 10),
            with_tone(with_tone(silent, 2, 4, 330.0, 0.006), 8, 10, 330.0, 0.006),
        )
        quiet, loud = held_moments([lead, backing], MOMENT)
        self.assertTrue(
            set(range(22, 38)) <= set(quiet) <= {*range(18, 42), *range(78, 102)}, quiet
        )
        self.assertTrue(set(range(82, 98)) <= set(loud) <= set(range(78, 102)), loud)
        self.assertEqual(held_moments([backing], MOMENT)[0], [])

    def test_noise_and_a_faint_hum_are_no_held_tone(self) -> None:
        noise = 0.2 * torch.randn(
            2, 12 * RATE, generator=torch.Generator().manual_seed(1)
        )
        self.assertEqual(held_moments([noise], MOMENT), ([], []))
        self.assertEqual(held_moments([sliding(12), 0.03 * noise], MOMENT), ([], []))
        hum = with_tone(torch.zeros(2, 12 * RATE), 0, 12, 250.0, 0.0002)
        self.assertEqual(held_moments([sliding(12) + hum], MOMENT), ([], []))

    def test_a_long_song_is_read_like_a_short_one(self) -> None:
        short, long = (with_tone(sliding(14), 11, 13), with_tone(sliding(40), 11, 13))
        self.assertEqual(held_moments([short], MOMENT), held_moments([long], MOMENT))

    def pool(
        self,
        share: float,
        names: tuple[str, ...] = ("dry_lead", "backing", "instrumental"),
        tone: str = "backing",
        again: bool = False,
    ) -> Pool:
        examples = made_examples(
            names, {"song": "made", "dry": True}, Recipe(near={"dry_lead": 0.5})
        )
        for name in names:
            examples.audio[0][name] = (
                (
                    with_tone(sliding(SECONDS), 14, 16)
                    if name == tone
                    else sliding(SECONDS)
                )
                .mul(FULL)
                .round()
                .to(torch.int16)
            )
        if again:
            examples.audio[0]["dry_lead"] = (
                with_tone(sliding(SECONDS), 4, 9, 330.0, 0.006)
                .mul(FULL)
                .round()
                .to(torch.int16)
            )
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean(),
            config=types.SimpleNamespace(window=WINDOW),
        )
        return Pool(
            examples,
            model,
            replace(Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1), held_windows=share),
        )

    def starts(self, pool: Pool, steps: int = 200) -> list[int]:
        pool.fill(0)
        return [int(start) for step in range(steps) for start in pool.batch(step)[2]]

    def test_the_share_goes_to_the_held_tone_of_any_voice_and_the_other_windows_stay(
        self,
    ) -> None:
        usual, held = (self.starts(self.pool(share)) for share in (0.0, 0.25))
        moved = [
            start for before, start in zip(usual, held, strict=False) if start != before
        ]
        self.assertTrue(
            all(13.7 * RATE - WINDOW <= start <= 16.3 * RATE for start in moved)
        )
        self.assertAlmostEqual(len(moved) / len(usual), 0.25, delta=0.04)
        self.assertLess(
            np.mean([13.7 * RATE - WINDOW <= start <= 16.3 * RATE for start in usual]),
            0.35,
        )

    def test_quiet_and_loud_tones_share_the_windows_in_two_halves(self) -> None:
        usual, held = (
            self.starts(self.pool(share, again=True)) for share in (0.0, 0.25)
        )
        moved = [
            start for before, start in zip(usual, held, strict=False) if start != before
        ]
        late = [start > 11 * RATE for start in moved]
        self.assertTrue(
            all(
                3.7 * RATE - WINDOW <= start <= 9.3 * RATE
                or 13.7 * RATE - WINDOW <= start <= 16.3 * RATE
                for start in moved
            )
        )
        self.assertAlmostEqual(np.mean(late), 0.5, delta=0.08)

    def test_a_song_whose_band_alone_holds_a_tone_keeps_its_windows(self) -> None:
        self.assertEqual(
            *(
                self.starts(self.pool(share, tone="instrumental"), 50)
                for share in (0.0, 0.25)
            )
        )

    def test_where_the_tone_lies_is_looked_for_once(self) -> None:
        pool = self.pool(0.25)
        pool.fill(0)
        found = pool.held[0]
        pool.fill(1)
        self.assertIs(pool.held[0], found)


if __name__ == "__main__":
    unittest.main()
