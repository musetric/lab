# ruff: noqa: PLR2004
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training import second_leads
from musetric_toolkit.stem_training.examples import Example, decibels
from musetric_toolkit.stem_training.song_unet import (
    LEVEL_FFT,
    LEVEL_HOP,
    RATE,
    STEMS,
    SongUNet,
)
from musetric_toolkit.stem_training.stem_loss import (
    DEMANDS,
    sounding_error,
    sung_pieces,
    whose_error,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import SMALL
from musetric_toolkit.stem_training.train import (
    BAND,
    SECOND_ASKS,
    Plan,
    Pool,
    leads_elsewhere,
    options,
    pinned_list,
    planned,
    sung_level,
)

setUpModule = use_catalog

WINDOW, LENGTH, STEPS = (2 * RATE, 30 * RATE, 30)
PLAN = Plan(1, [], True, 8, 1, 4, 6, 0.0001, 1, 3, 1, different=True)
LAGS = [[3.0 * row, [-8.0, 4.0, 11.0]] for row in range(9)]
LEVELS = SongUNet(SMALL).song_levels
ONLY_THE_BAND = torch.tensor(
    [SECOND_ASKS * (name == "instrumental") for name in DEMANDS]
)


class MadeExamples:

    def __init__(self, silent_from: int = LENGTH) -> None:
        self.songs = [
            {
                "song": str(number),
                "heard": {"voices": [str(number)]},
                "stems": {
                    "instrumental": {"sha256": f"band {number}"},
                    "voices" if number == 3 else "dry_lead": {"sha256": str(number)},
                },
            }
            for number in range(12)
        ]
        self.device, self.silent_from = (torch.device("cpu"), silent_from)

    def plain(self, index: int, *_) -> Example:
        stems = (
            0.1
            * torch.randn(
                len(STEMS), 2, LENGTH, generator=torch.Generator().manual_seed(index)
            )
            * torch.linspace(1, 2, LENGTH)
        )
        stems[:2, :, self.silent_from :] = 0
        return Example(
            str(index),
            stems,
            torch.ones(len(DEMANDS)),
            {},
            False,
            noise=0.3 * stems[BAND],
        )

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return int(draw.integers(LENGTH - window))


class SecondLeadsTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)
        self.table = self.listed(
            "lead", {str(number): LAGS for number in range(12) if number != 7}
        )

    def listed(self, pin: str, places: dict[str, list]) -> pathlib.Path:
        path = self.folder / f"table-{pin}.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "song": song,
                        pin: f"band {song}" if pin == "band" else song,
                        "places": rows,
                    }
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
            {"second_leads": share, "second_places": pinned_list(self.table)}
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
                pool.seconds,
                {example.song: example for example, _ in pool.slots},
            )

    def test_the_lead_of_the_other_place_is_added_and_only_the_band_is_asked_and_all_else_stays(  # noqa: E501
        self,
    ) -> None:
        laid, windows, under = (0, 0, [])
        for usual, new in zip(
            self.steps(self.pool(0.0)), self.steps(self.pool(0.5)), strict=True
        ):
            self.assertEqual((usual[0], usual[2]), (new[0], []))
            self.assertTrue(
                torch.equal(usual[1][2], new[1][2])
                and torch.equal(usual[1][4], new[1][4])
            )
            for index, told in enumerate(new[2]):
                windows += 1
                old, now = (usual[1][0][index], new[1][0][index])
                self.assertTrue(torch.equal(old[1:], now[1:]))
                if "lag_s" not in told:
                    self.assertTrue(
                        all(
                            torch.equal(usual[1][part][index], new[1][part][index])
                            for part in (0, 1, 3)
                        )
                    )
                    continue
                laid += 1
                under.append(told["under_db"])
                start = int(new[1][2][index])
                at, song = (
                    start + round(told["lag_s"] * RATE),
                    new[3][told["song"]].stems.float(),
                )
                there = song[:2, :, at : at + WINDOW].sum(0)
                torch.testing.assert_close(
                    now[0] - old[0],
                    decibels(told["gain_db"]) * there,
                    rtol=0.01,
                    atol=0.002,
                )
                self.assertAlmostEqual(
                    told["under_db"],
                    20
                    * np.log10(
                        sung_level(old[:2].sum(0)) / sung_level(now[0] - old[0])
                    ),
                    delta=0.1,
                )
                self.assertTrue(torch.equal(new[1][3][index], ONLY_THE_BAND))
                song[:, :, start : start + WINDOW] = now
                heard, levels = (LEVELS(song.sum(0)), new[1][1][index])
                first, end = (
                    max((start - LEVEL_FFT) // LEVEL_HOP, 0),
                    (start + WINDOW + LEVEL_FFT) // LEVEL_HOP + 1,
                )
                torch.testing.assert_close(levels, heard, rtol=0, atol=0.002)
                self.assertGreater(
                    float((levels - usual[1][1][index])[..., first:end].abs().max()),
                    0.05,
                )
                self.assertTrue(
                    torch.equal(levels[..., end:], usual[1][1][index][..., end:])
                )
        self.assertAlmostEqual(laid / windows, 0.42, delta=0.12)
        self.assertTrue(-0.1 <= min(under) < 1 and 6 < max(under) <= 12.1)
        self.assertAlmostEqual(
            sum(db <= 6 for db in under) / len(under), 0.8, delta=0.15
        )

    def test_a_part_of_them_lose_their_band_and_the_others_are_as_without(self) -> None:
        alone, laid = (0, 0)
        for with_bands, some in zip(
            self.steps(self.pool(1.0, noise=0.5)),
            self.steps(self.pool(1.0, second_alone=0.3, noise=0.5)),
            strict=True,
        ):
            for index, (usual, told) in enumerate(
                zip(with_bands[2], some[2], strict=False)
            ):
                laid += "lag_s" in told
                self.assertEqual(
                    usual,
                    {name: value for name, value in told.items() if name != "alone"},
                )
                old, new = (with_bands[1], some[1])
                if "alone" not in told:
                    self.assertTrue(
                        all(
                            torch.equal(old[part][index], new[part][index])
                            for part in (0, 1, 3)
                        )
                        and torch.equal(old[5][0][index], new[5][0][index])
                    )
                    continue
                alone += 1
                self.assertTrue(torch.equal(old[0][index, :BAND], new[0][index, :BAND]))
                self.assertEqual(
                    float(new[0][index, BAND].abs().max())
                    + float(new[5][0][index].abs().max()),
                    0,
                )
                song, start = (some[3][told["song"]].stems.float(), int(new[2][index]))
                song[:, :, start : start + WINDOW] = new[0][index]
                torch.testing.assert_close(
                    new[1][index], LEVELS(song.sum(0)), rtol=0, atol=0.002
                )
        self.assertAlmostEqual(alone / laid, 0.3, delta=0.13)

    def test_a_song_out_of_the_table_and_a_silent_lead_get_none(self) -> None:
        songs = {
            told["song"]
            for _, _, seconds, _ in self.steps(self.pool(1.0))
            for told in seconds
            if "lag_s" in told
        }
        self.assertIn("3", songs)
        self.assertNotIn("7", songs)
        told = [
            one
            for _, _, seconds, _ in self.steps(self.pool(1.0, MadeExamples(15 * RATE)))
            for one in seconds
        ]
        laid = [one for one in told if "lag_s" in one]
        self.assertTrue(laid)
        self.assertFalse(
            [
                one
                for one in laid
                if one["start_s"] >= 15 or one["start_s"] + one["lag_s"] >= 15
            ]
        )

    def test_a_window_whose_band_was_moved_gets_none(self) -> None:
        bands = pinned_list(
            self.listed("band", {str(number): LAGS for number in range(12)})
        )
        pool, both = (self.pool(1.0, moved_bands=0.5, moved_places=bands), 0)
        for _, (_, _, _, weights, _, _), seconds, _ in self.steps(pool):
            for moved, second, asked in zip(pool.moved, seconds, weights, strict=False):
                self.assertFalse("lag_s" in moved and "lag_s" in second)
                self.assertEqual(torch.equal(asked, ONLY_THE_BAND), "lag_s" in second)
                both += "lag_s" in second
        self.assertGreater(both, 10)

    def test_what_is_asked_tells_voice_from_band_and_no_voice_from_another(
        self,
    ) -> None:
        draw = torch.Generator().manual_seed(3)
        stems, asked = (
            0.1 * torch.randn(1, len(STEMS), 2, WINDOW, generator=draw),
            ONLY_THE_BAND[None],
        )
        swapped = stems[:, [2, 1, 0, 3, 4]]
        said = torch.randn(1, len(STEMS), 32, 16, generator=draw)
        whose = [
            whose_error(said, wanted, asked, 1024, 256)
            for wanted in (stems, swapped, stems[:, [4, 1, 2, 3, 0]])
        ]
        torch.testing.assert_close(whose[0], whose[1])
        self.assertNotAlmostEqual(float(whose[0]), float(whose[2]), places=4)
        self.assertEqual(
            float(sung_pieces(stems, asked, 32, 16, 1024, 256)[-1].sum()), 0
        )
        self.assertEqual(
            float(sounding_error(torch.randn(1, 8, 4, generator=draw), stems, asked)), 0
        )

    def test_the_table_belongs_to_the_leads_of_the_run(self) -> None:
        songs = MadeExamples().songs
        plan = replace(PLAN, second_leads=0.5, second_places=pinned_list(self.table))
        self.assertEqual(
            sorted(leads_elsewhere(plan, songs)),
            sorted({str(number) for number in range(12)} - {"7"}),
        )
        self.assertEqual(leads_elsewhere(PLAN, songs), {})
        with self.assertRaisesRegex(
            SystemExit, "another lead than this list has in 4$"
        ):
            leads_elsewhere(
                plan,
                [*songs[:4], {**songs[4], "stems": {"dry_lead": {"sha256": "other"}}}],
            )

    def test_a_chance_needs_a_table_and_songs_as_they_are(self) -> None:

        def plan_of(*given: str) -> Plan:
            return planned(options().parse_args([str(self.folder / "run"), *given]))

        places = ("--second-places", str(self.table))
        plan = plan_of("--plain", "--second-leads", "0.5", *places)
        self.assertEqual(
            (plan.second_leads, plan.second_places), (0.5, pinned_list(self.table))
        )
        for given in (
            ("--plain", "--second-leads", "0.5"),
            ("--plain", *places),
            ("--second-leads", "0.5", *places),
        ):
            with self.assertRaisesRegex(SystemExit, "go together and with --plain"):
                plan_of(*given)
        with self.assertRaisesRegex(SystemExit, "a chance from 0 to 1"):
            plan_of("--plain", "--second-leads", "1.5", *places)
        self.assertEqual(
            plan_of(
                "--plain", "--second-leads", "0.5", "--second-alone", "0.1", *places
            ).second_alone,
            0.1,
        )
        with self.assertRaisesRegex(SystemExit, "goes with --second-leads"):
            plan_of("--plain", "--second-alone", "0.1")


class PlacesTests(unittest.TestCase):

    def sung(self, words: int, take: int) -> np.ndarray:
        said, draw = (np.random.default_rng(words), np.random.default_rng(1000 + take))
        wave = np.zeros(12 * RATE)
        for first in np.sort(said.uniform(0.05, 11.6, 36)):
            at, length = (
                round((first + draw.uniform(0, 0.02)) * RATE),
                round(0.3 * RATE),
            )
            wave[at : at + length] += (
                np.exp(-np.arange(length) / 6000)
                * np.repeat(draw.standard_normal(length // 4 + 1), 4)[:length]
            )
        return 0.1 * wave

    def test_other_words_are_a_place_and_the_same_words_a_copy_or_a_silence_are_none(
        self,
    ) -> None:
        first = self.sung(1, 1)
        wave = np.concatenate(
            (
                first,
                self.sung(2, 2),
                self.sung(1, 3),
                first,
                0 * first,
                0.01 * self.sung(3, 4),
                self.sung(4, 5),
                first,
            )
        ).astype(np.float32)
        lags = [12.0 * number for number in range(1, 7)]
        self.assertEqual(
            second_leads.together(wave, [[0.0, lags], [36.0, [-36.0]]]),
            [[0.0, [12.0, 72.0]]],
        )
        onsets = second_leads.Onsets(wave)
        self.assertGreater(onsets.alike(0, 2400), 0.5)
        self.assertLess(onsets.alike(0, 1200), 0.33)

    def test_a_song_without_places_or_without_a_lead_is_left_out(self) -> None:
        song = {
            "song": "a",
            "stems": {"instrumental": {"sha256": "x"}, "backing": {"sha256": "y"}},
        }
        self.assertIsNone(
            second_leads.row_of(song, {"band": "x", "places": LAGS}, self.folder_of())
        )
        led = {"song": "a", "stems": {**song["stems"], "dry_lead": {"sha256": "z"}}}
        self.assertIsNone(
            second_leads.row_of(led, {"band": "x", "stays": "why"}, self.folder_of())
        )
        with self.assertRaisesRegex(SystemExit, "another band"):
            second_leads.row_of(
                led, {"band": "other", "places": LAGS}, self.folder_of()
            )

    def folder_of(self) -> pathlib.Path:
        return pathlib.Path("nowhere")


if __name__ == "__main__":
    unittest.main()
