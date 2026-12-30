# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import torch

from musetric_toolkit.stem_training import moved_places
from musetric_toolkit.stem_training.examples import Example
from musetric_toolkit.stem_training.song_unet import (
    LEVEL_FFT,
    LEVEL_HOP,
    RATE,
    STEMS,
    SongUNet,
)
from musetric_toolkit.stem_training.stem_loss import DEMANDS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import SMALL
from musetric_toolkit.stem_training.train import (
    BAND,
    Plan,
    Pool,
    bands_elsewhere,
    free_places,
    options,
    pinned_list,
    planned,
)

setUpModule = use_catalog

WINDOW, LENGTH, STEPS = (2 * RATE, 30 * RATE, 30)
PLAN = Plan(1, [], True, 8, 1, 4, 6, 0.0001, 1, 3, 1, different=True)
LAGS = [[3.0 * row, [lag for lag in (-8.0, 4.0, 11.0)]] for row in range(9)]
LEVELS = SongUNet(SMALL).song_levels


class MadeExamples:

    def __init__(self, **notes) -> None:
        self.songs = [
            {
                "song": str(number),
                "heard": {"voices": [str(number)]},
                "stems": {"instrumental": {"sha256": str(number)}},
            }
            for number in range(12)
        ]
        self.device, self.notes, self.softer = (torch.device("cpu"), notes, 1.0)

    def plain(self, index: int, *_) -> Example:
        stems = (
            0.1
            * torch.randn(
                len(STEMS), 2, LENGTH, generator=torch.Generator().manual_seed(index)
            )
            * torch.linspace(1, 2, LENGTH)
        )
        stems[:, :, 20 * RATE :] *= self.softer
        return Example(
            str(index),
            stems,
            torch.ones(len(DEMANDS)),
            dict(self.notes),
            False,
            noise=0.3 * stems[BAND],
        )

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return int(draw.integers(LENGTH - window))


class MovedBandsTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)
        self.table = self.listed(
            {str(number): LAGS for number in range(12) if number != 7}
        )

    def listed(self, places: dict[str, list], **other) -> pathlib.Path:
        path = self.folder / f"table-{len(list(self.folder.iterdir()))}.json"
        path.write_text(
            json.dumps(
                [
                    {"song": song, "band": song, "places": rows, **other}
                    for song, rows in places.items()
                ]
            ),
            encoding="utf-8",
        )
        return path

    def pool(
        self, share: float, examples: MadeExamples | None = None, **changes
    ) -> Pool:
        model = types.SimpleNamespace(
            song_levels=LEVELS, config=types.SimpleNamespace(window=WINDOW)
        )
        given = (
            {"moved_bands": share, "moved_places": pinned_list(self.table)}
            if share
            else {}
        )
        return Pool(
            examples or MadeExamples(), model, replace(PLAN, **given, **changes)
        )

    def steps(self, pool: Pool, steps: int = STEPS):
        pool.resume(0)
        for step in range(steps):
            told = pool.fill(step)
            yield (
                told,
                pool.batch(step),
                pool.moved,
                {example.song: example for example, _ in pool.slots},
            )

    def test_the_band_of_a_moved_window_is_the_songs_own_from_there_as_loud_as_it_was_and_all_else_stays(  # noqa: E501
        self,
    ) -> None:
        moved, windows, lags = (0, 0, set())
        for usual, new in zip(
            self.steps(self.pool(0.0)), self.steps(self.pool(0.5)), strict=True
        ):
            self.assertEqual((usual[0], usual[2]), (new[0], []))
            for old_part, new_part in zip(usual[1][2:5], new[1][2:5], strict=True):
                self.assertTrue(torch.equal(old_part, new_part))
            for index, told in enumerate(new[2]):
                windows += 1
                old, now = (usual[1][0][index], new[1][0][index])
                self.assertTrue(torch.equal(old[:BAND], now[:BAND]))
                if "lag_s" not in told:
                    self.assertTrue(
                        torch.equal(old, now)
                        and torch.equal(usual[1][1][index], new[1][1][index])
                    )
                    continue
                moved += 1
                lags.add(told["lag_s"])
                start = int(new[1][2][index])
                at, song = (
                    start + round(told["lag_s"] * RATE),
                    new[3][told["song"]].stems.float(),
                )
                there = song[BAND, :, at : at + WINDOW]
                torch.testing.assert_close(
                    now[BAND],
                    there * (old[BAND].double().norm() / there.double().norm()),
                )
                self.assertAlmostEqual(
                    told["gain_db"],
                    float(20 * torch.log10(old[BAND].norm() / there.norm())),
                    delta=0.06,
                )
                song[:, :, start : start + WINDOW] = now
                heard, levels = (LEVELS(song.sum(0)), new[1][1][index])
                first, end = (
                    (start - LEVEL_FFT) // LEVEL_HOP,
                    (start + WINDOW + LEVEL_FFT) // LEVEL_HOP + 1,
                )
                torch.testing.assert_close(levels, heard, rtol=0, atol=0.002)
                self.assertGreater(
                    float(
                        (levels - usual[1][1][index])[..., max(first, 0) : end]
                        .abs()
                        .max()
                    ),
                    0.05,
                )
                self.assertTrue(
                    torch.equal(levels[..., end:], usual[1][1][index][..., end:])
                )
                self.assertTrue(
                    torch.equal(
                        levels[..., : max(first, 0)],
                        usual[1][1][index][..., : max(first, 0)],
                    )
                )
        self.assertAlmostEqual(moved / windows, 0.5 * 11 / 12, delta=0.12)
        self.assertEqual(lags, {-8.0, 4.0, 11.0})

    def test_a_strange_band_and_a_song_that_is_not_in_the_table_stay(self) -> None:
        for _, _, moved, _ in self.steps(self.pool(1.0, MadeExamples(band="another"))):
            self.assertEqual({told.get("band") for told in moved}, {"another"})
            self.assertFalse(any("lag_s" in told for told in moved))
        songs = {
            told["song"]
            for _, _, moved, _ in self.steps(self.pool(1.0))
            for told in moved
            if "lag_s" in told
        }
        self.assertIn("6", songs)
        self.assertNotIn("7", songs)

    def test_a_place_much_softer_than_the_own_one_is_not_brought_up(self) -> None:
        examples = MadeExamples()
        examples.softer = 0.1
        starts = [
            (told["start_s"], told["lag_s"])
            for _, _, moved, _ in self.steps(self.pool(1.0, examples))
            for told in moved
            if "lag_s" in told
        ]
        self.assertTrue(any((start + lag < 18 for start, lag in starts)))
        self.assertFalse([one for one in starts if one[0] < 18 and sum(one) > 20])

    def test_the_noise_of_the_band_moves_with_it(self) -> None:
        heard = 0
        for _, (stems, _, _, _, _, (noise, _)), moved, _ in self.steps(
            self.pool(1.0, noise=0.5), 8
        ):
            for index, told in enumerate(moved):
                heard += "lag_s" in told
                torch.testing.assert_close(
                    noise[index], 0.3 * stems[index, BAND], rtol=0, atol=0.003
                )
        self.assertGreater(heard, 10)

    def test_a_place_lies_in_the_song_and_beside_what_is_skipped(self) -> None:
        example = Example(
            "a",
            torch.zeros(len(STEMS), 2, LENGTH),
            torch.zeros(1),
            {},
            skipped=[(12 * RATE, 13 * RATE)],
        )

        def seconds(start, rows=LAGS):
            return [
                at / RATE
                for at in free_places(rows, round(start * RATE), example, WINDOW)
            ]

        self.assertEqual(seconds(4.0), [8.0, 15.0])
        self.assertEqual(seconds(7.5), [18.5])
        self.assertEqual(seconds(9.0), [1.0, 13.0, 20.0])
        self.assertEqual(seconds(24.5), [16.5])
        self.assertEqual(seconds(25.6), [])
        self.assertEqual(seconds(4.0, []), [])

    def test_the_table_belongs_to_the_bands_of_the_run(self) -> None:
        songs = MadeExamples().songs
        plan = replace(PLAN, moved_bands=0.5, moved_places=pinned_list(self.table))
        self.assertEqual(
            sorted(bands_elsewhere(plan, songs)),
            sorted({str(number) for number in range(12)} - {"7"}),
        )
        self.assertEqual(bands_elsewhere(PLAN, songs), {})
        with self.assertRaisesRegex(
            SystemExit, "another band than this list has in 3$"
        ):
            bands_elsewhere(
                plan,
                [
                    *songs[:3],
                    {**songs[3], "stems": {"instrumental": {"sha256": "other"}}},
                ],
            )
        with self.assertRaisesRegex(SystemExit, "names no song"):
            bands_elsewhere(plan, songs[7:8])

    def test_a_chance_needs_a_table_and_songs_as_they_are(self) -> None:

        def plan_of(*given: str) -> Plan:
            return planned(options().parse_args([str(self.folder / "run"), *given]))

        places = ("--moved-places", str(self.table))
        plan = plan_of("--plain", "--moved-bands", "0.5", *places)
        self.assertEqual(
            (plan.moved_bands, plan.moved_places), (0.5, pinned_list(self.table))
        )
        for given in (
            ("--plain", "--moved-bands", "0.5"),
            ("--plain", *places),
            ("--moved-bands", "0.5", *places),
        ):
            with self.assertRaisesRegex(SystemExit, "go together and with --plain"):
                plan_of(*given)
        with self.assertRaisesRegex(SystemExit, "a chance from 0 to 1"):
            plan_of("--plain", "--moved-bands", "1.5", *places)


class PlacesTests(unittest.TestCase):
    BAR, TONES = (4.0, (220.0, 261.63, 329.63, 392.0, 440.0, 493.88))

    def take(self, bars: list[int], seed: int) -> np.ndarray:
        draw, length = (np.random.default_rng(seed), round(self.BAR * RATE))
        at, parts = (np.arange(length) / RATE, [])
        for bar in bars:
            steps = np.random.default_rng(bar)
            wave = sum(
                np.sin(
                    2
                    * np.pi
                    * (
                        self.TONES[tone] * at
                        + np.interp(at, np.arange(0, 4.2, 0.1), draw.random(42))
                    )
                )
                for tone in steps.choice(len(self.TONES), 3, replace=False)
            )
            for beat in steps.choice(16, 6, replace=False):
                first = round(beat * length / 16)
                hit = np.exp(-np.arange(length - first) / 2000) * draw.standard_normal(
                    length - first
                )
                wave[first:] += 4 * hit
            parts.append(0.05 * wave)
        return np.concatenate(parts).astype(np.float32)

    def test_the_same_bars_played_again_are_found_and_a_copy_is_not(self) -> None:
        song, other = ([1, 2, 3, 4, 5], [6, 7])
        first = self.take(song, 1)
        rows = moved_places.places_in(
            np.concatenate((first, self.take(other, 2), self.take(song, 3))), []
        )
        self.assertEqual((rows[0][0], rows[1][0]), (0.0, 3.0))
        for _start, lags in (row for row in rows if row[0] <= 8):
            self.assertAlmostEqual(lags[0], 28.0, delta=0.02)
        copied = moved_places.places_in(
            np.concatenate((first, self.take(other, 2), first)), []
        )
        self.assertFalse(
            [lag for _, lags in copied for lag in lags if abs(abs(lag) - 28) < 0.5]
        )
        barred = moved_places.places_in(
            np.concatenate((first, self.take(other, 2), self.take(song, 3))),
            [(29.0, 30.0)],
        )
        self.assertFalse(
            [
                1
                for start, lags in barred
                for lag in lags
                if start + lag < 30 < start + lag + 11.0
            ]
        )

    def test_a_singer_who_sounds_in_the_band_is_told(self) -> None:
        voice, band = (
            self.take([1, 2, 3, 4, 5, 6], 4),
            self.take([1, 2, 3, 4, 5, 6], 5),
        )
        self.assertIsNone(moved_places.singer_there(voice, band))
        self.assertRegex(
            moved_places.singer_there(voice, band + 0.2 * np.roll(voice, 900)),
            "over the rest",
        )

    def test_songs_that_stay_are_told_and_have_no_places(self) -> None:
        song = {
            "song": "a",
            "stems": {
                "instrumental": {"sha256": "x", "file": "band.flac"},
                "dry_lead": {"sha256": "y", "file": "lead.flac"},
            },
        }
        self.assertEqual(
            moved_places.row_of(song, pathlib.Path("nowhere"), {"a": "why"}),
            {"song": "a", "band": "x", "stays": "why"},
        )
        waves = {
            "band.flac": self.take([1, 2, 3, 4, 5, 6], 5),
            "lead.flac": self.take([1, 2, 3, 4, 5, 6], 4),
        }
        with mock.patch.object(
            moved_places.sf, "read", lambda path, **_: (waves[path.name][:, None], RATE)
        ):
            self.assertNotIn(
                "stays", moved_places.row_of(song, pathlib.Path("nowhere"), {})
            )
            waves["band.flac"] = waves["band.flac"] + 0.2 * waves["lead.flac"]
            self.assertIn(
                "dry_lead and the band hold one sound",
                moved_places.row_of(song, pathlib.Path("nowhere"), {})["stays"],
            )


if __name__ == "__main__":
    unittest.main()
