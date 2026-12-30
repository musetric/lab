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

from musetric_toolkit.stem_training import laid, laid_tracks, train
from musetric_toolkit.stem_training.examples import FULL, Example, Examples
from musetric_toolkit.stem_training.song_unet import RATE, STEMS, SongUNet
from musetric_toolkit.stem_training.stem_loss import DEMANDS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import SMALL
from musetric_toolkit.stem_training.train import (
    BAND,
    Plan,
    Pool,
    options,
    pinned_list,
    planned,
)

setUpModule = use_catalog

WINDOW, LENGTH, STEPS = (8 * RATE, 40 * RATE, 40)
PLAN = Plan(1, [], True, 8, 1, 4, 6, 0.0001, 1, 3, 1, different=True)
LEVELS = SongUNet(SMALL).song_levels
SUNG = [(0.0, 9.0), (13.0, 20.0), (26.0, 31.0)]


def noise(seed: int, length: int = LENGTH) -> torch.Tensor:
    return torch.randn(2, length, generator=torch.Generator().manual_seed(seed))


class MadeExamples:

    def __init__(self, **notes) -> None:
        self.songs = [
            {
                "song": str(number),
                "heard": {"voices": [str(number)]},
                "stems": {
                    "instrumental": {"sha256": f"band {number}"},
                    "dry_lead": {"sha256": str(number)},
                },
            }
            for number in range(12)
        ]
        self.device, self.notes = (torch.device("cpu"), notes)
        self.tracks = {
            str(number): [
                (
                    {"name": "flute", "sounds": [[1.0, 30.0]], "held": [5.0, 12.0]},
                    (0.02 * noise(100 + number) * FULL).round().to(torch.int16),
                )
            ]
            for number in range(12)
            if number != 7
        }

    def plain(self, index: int, *_) -> Example:
        stems = 0.05 * torch.stack(
            [noise(10 * index + stem) for stem in range(len(STEMS))]
        )
        silent = torch.ones(LENGTH, dtype=torch.bool)
        for begin, end in SUNG:
            silent[round(begin * RATE) : round(end * RATE)] = False
        stems[:BAND, :, silent] = 0
        return Example(str(index), stems, torch.ones(len(DEMANDS)), dict(self.notes))

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return int(draw.integers(LENGTH - window))

    as_in_band = Examples.as_in_band


class PoolTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)

    def written(self, name: str, rows: list) -> dict[str, str]:
        path = self.folder / name
        path.write_text(json.dumps(rows), encoding="utf-8")
        return pinned_list(path)

    def pool(self, examples: MadeExamples | None = None, **changes) -> Pool:
        return Pool(
            examples or MadeExamples(),
            types.SimpleNamespace(
                song_levels=LEVELS, config=types.SimpleNamespace(window=WINDOW)
            ),
            replace(PLAN, **changes),
        )

    def steps(self, pool: Pool, steps: int = STEPS):
        pool.resume(0)
        for step in range(steps):
            told = pool.fill(step)
            yield (
                told,
                pool.batch(step),
                pool.laid,
                {example.song: example for example, _ in pool.slots},
            )

    def test_only_the_band_of_a_share_gets_one_instrument_and_all_else_stays(
        self,
    ) -> None:
        got, windows, kinds, over = (0, 0, [], [])
        for usual, new in zip(
            self.steps(self.pool()),
            self.steps(self.pool(laid_tracks=0.6, laid_moved=0.5)),
            strict=True,
        ):
            self.assertEqual(usual[0], new[0])
            for old_part, new_part in zip(usual[1][2:5], new[1][2:5], strict=True):
                self.assertTrue(torch.equal(old_part, new_part))
            for index, told in enumerate(new[2]):
                old, now = (usual[1][0][index], new[1][0][index])
                windows += told["song"] != "7"
                if "kind" not in told:
                    self.assertTrue(
                        torch.equal(old, now)
                        and torch.equal(usual[1][1][index], new[1][1][index])
                    )
                    continue
                got += 1
                self.assertNotEqual(told["song"], "7")
                self.assertTrue(torch.equal(now[:BAND], old[:BAND]))
                piece = now[BAND] - old[BAND]
                begin, end = (
                    round(told["begin_s"] * RATE),
                    round(told["end_s"] * RATE),
                )
                self.assertLess(
                    float(piece[:, :begin].abs().amax()) if begin else 0.0, 1e-06
                )
                self.assertLess(
                    float(piece[:, end:].abs().amax()) if end < WINDOW else 0.0, 1e-06
                )
                example = new[3][told["song"]]
                if told["gain_db"] < 20:
                    self.assertAlmostEqual(
                        20
                        * np.log10(
                            laid.sung_level(piece)
                            / laid.sung_level(example.stems[:BAND].sum(0))
                        ),
                        told["over_db"],
                        delta=0.2,
                    )
                song = example.stems.clone()
                song[:, :, int(new[1][2][index]) : int(new[1][2][index]) + WINDOW] = now
                torch.testing.assert_close(
                    new[1][1][index], LEVELS(song.sum(0)), rtol=0, atol=0.002
                )
                kinds.append(told["kind"])
                over.append(told["over_db"] > 0)
        self.assertAlmostEqual(got / windows, 0.6, delta=0.12)
        self.assertEqual(set(kinds), {"through", "edge", "alone"})
        self.assertTrue(0 < sum(over) < got / 2)

    def test_a_piece_alone_is_two_seconds_from_any_voice_and_one_at_an_edge_lies_over_it(  # noqa: E501
        self,
    ) -> None:
        alone, edges = (0, 0)
        for _, _, told, _ in self.steps(self.pool(laid_tracks=1.0), 40):
            for row in told:
                begin, end = (
                    (row["start_s"] + row[name] for name in ("begin_s", "end_s"))
                    if "kind" in row
                    else (0, 0)
                )
                if row.get("kind") == "alone":
                    alone += 1
                    self.assertTrue(
                        all(
                            (
                                end <= first - 1.9 or begin >= last + 1.9
                                for first, last in SUNG
                            )
                        ),
                        (row, begin, end),
                    )
                if row.get("kind") == "edge":
                    edges += 1
                    self.assertTrue(
                        any(begin < edge < end for pair in SUNG for edge in pair),
                        (row, begin, end),
                    )
        self.assertTrue(alone > 5 and edges > 5)

    def test_a_window_with_a_second_voice_is_the_same_as_without_this_lesson(
        self,
    ) -> None:
        places = self.written(
            "leads.json",
            [
                {
                    "song": str(number),
                    "lead": str(number),
                    "places": [[3.0 * row, [-8.0, 4.0, 11.0]] for row in range(11)],
                }
                for number in range(12)
            ],
        )
        second = dict(second_leads=0.5, second_places=places)
        alone, both = (self.pool(**second), self.pool(**second, laid_tracks=0.7))
        seconds, pieces = (0, 0)
        for old, new in zip(self.steps(alone), self.steps(both), strict=True):
            self.assertEqual(alone.seconds, both.seconds)
            for index, (told, lead) in enumerate(
                zip(new[2], both.seconds, strict=False)
            ):
                self.assertFalse("kind" in told and "lag_s" in lead)
                seconds, pieces = (
                    seconds + ("lag_s" in lead),
                    pieces + ("kind" in told),
                )
                if "kind" not in told:
                    self.assertTrue(
                        all(
                            torch.equal(old[1][part][index], new[1][part][index])
                            for part in range(4)
                        )
                    )
        self.assertTrue(seconds > 20 and pieces > 20)

    def test_half_of_the_windows_come_from_the_places_that_were_found(self) -> None:
        row = {
            "song": "3",
            "start_s": 4.0,
            "kind": "through",
            "track": "flute",
            "at_s": 2.0,
            "semitones": 3.0,
            "begin_s": 0.0,
            "end_s": 8.0,
            "fades_s": [0.0, 0.0],
            "over_db": -3.0,
        }
        found = self.written("found.json", [{**row, "comes_s": 1.0}])
        for examples in (MadeExamples(), MadeExamples(band="another")):
            theirs = [
                (told, float(starts[index]))
                for _, (_, _, starts, *_), laid_there, _ in self.steps(
                    self.pool(examples, laid_tracks=1.0, laid_places=found), 60
                )
                for index, told in enumerate(laid_there)
                if told["song"] == "3"
            ]
            share = sum(("found" in told for told, _ in theirs)) / len(theirs)
            self.assertAlmostEqual(share, train.FOUND, delta=0.25)
            for told, start in theirs:
                if "found" in told:
                    self.assertEqual(start, 4 * RATE)
                    self.assertEqual(
                        {name: told[name] for name in ("track", "at_s", "over_db")},
                        {name: row[name] for name in ("track", "at_s", "over_db")},
                    )


class PieceTests(unittest.TestCase):

    def test_a_piece_begins_where_it_is_told_and_is_moved_as_a_whole(self) -> None:
        at = torch.arange(20 * RATE) / RATE
        wave = (
            (0.3 * torch.sin(2 * torch.pi * 440 * at).expand(2, -1) * (at > 5) * FULL)
            .round()
            .to(torch.int16)
        )
        for semitones in (0.0, 3.0, -4.5):
            row = {
                "at_s": 4.0,
                "semitones": semitones,
                "begin_s": 1.0,
                "end_s": 6.0,
                "fades_s": [0.05, 0.05],
            }
            piece = laid.piece_of(wave, row, 8 * RATE, torch.device("cpu"))
            self.assertEqual(piece.shape, (2, 8 * RATE))
            sounds = torch.nonzero(piece[0].abs() > 0.05).flatten()
            self.assertAlmostEqual(
                float(sounds[0]) / RATE, 1 + 1 / 2 ** (semitones / 12), delta=0.05
            )
            self.assertAlmostEqual(float(sounds[-1]) / RATE, 6, delta=0.05)
            heard = (
                torch.fft.rfft(
                    piece[0, 3 * RATE : 5 * RATE] * torch.hann_window(2 * RATE)
                )
                .abs()
                .argmax()
                / 2
            )
            self.assertAlmostEqual(
                12 * np.log2(float(heard) / 440), semitones, delta=0.35
            )

    def test_a_piece_past_either_end_of_its_track_is_silent_there(self) -> None:
        wave = (0.3 * noise(1, 4 * RATE).clamp(-1, 1) * FULL).to(torch.int16)
        for at in (-3.0, 2.0, 30.0):
            for semitones in (0.0, 4.0):
                piece = laid.piece_of(
                    wave,
                    {
                        "at_s": at,
                        "semitones": semitones,
                        "begin_s": 0.0,
                        "end_s": 8.0,
                        "fades_s": [0.0, 0.0],
                    },
                    8 * RATE,
                    torch.device("cpu"),
                )
                self.assertEqual(piece.shape, (2, 8 * RATE))
                self.assertEqual(float(piece.abs().amax()) > 0, at < 30)
        self.assertEqual(laid.as_loud(torch.zeros(2, RATE), 1.0, 0.0), 0.0)

    def test_edges_and_pauses_are_where_the_voice_ends_and_begins(self) -> None:
        self.assertEqual(
            laid.edges_of([(0.0, 3.0), (5.0, 5.2), (6.0, 11.0)], 11.0),
            [(3.0, True), (6.0, False)],
        )
        self.assertEqual(
            laid.pauses_of([(2.0, 3.0), (9.0, 13.0)], 2.0, 11.0, 2.0), [(5.0, 7.0)]
        )
        self.assertEqual(
            laid.pauses_of([(6.0, 7.0)], 0.0, 11.0, 2.0), [(0.0, 4.0), (9.0, 11.0)]
        )


class TableTests(unittest.TestCase):

    def test_a_note_that_stands_is_held_and_one_that_glides_or_a_hiss_is_not(
        self,
    ) -> None:
        at = torch.arange(6 * RATE) / RATE
        still = torch.sin(2 * torch.pi * 440 * at)
        glides = torch.sin(2 * torch.pi * torch.cumsum(300 * 2 ** (at * 2), 0) / RATE)
        for wave, held in (
            (still, True),
            (glides, False),
            (noise(3, 6 * RATE)[0] * 0.2, False),
        ):
            self.assertEqual(
                bool(laid_tracks.held_notes(laid_tracks.spectra(wave.expand(2, -1)))),
                held,
            )
        half = still * (at > 3)
        self.assertEqual(
            len(laid_tracks.passages(laid_tracks.spectra(half.expand(2, -1)))), 1
        )
        self.assertAlmostEqual(
            laid_tracks.passages(laid_tracks.spectra(half.expand(2, -1)))[0][0],
            3,
            delta=0.15,
        )

    def test_what_comes_into_the_voices_is_counted_alone_and_beside_a_voice(
        self,
    ) -> None:
        piece, silent = (0.1 * noise(5, 4 * RATE), torch.arange(80) >= 40)
        band = piece + 0.05 * noise(6, 4 * RATE)
        self.assertEqual(
            laid_tracks.comes(0 * piece, 0 * piece, piece, band, silent), (0.0, 0.0)
        )
        self.assertEqual(
            laid_tracks.comes(0.5 * piece, 0 * piece, piece, band, silent), (2.0, 1.8)
        )
        alone, beside = laid_tracks.comes(0.05 * piece, 0 * piece, piece, band, silent)
        self.assertTrue(alone > 1.9 and beside == 0)

    def test_the_moments_a_network_takes_for_a_voice_are_found_at_each_speed_and_laid_in(  # noqa: E501
        self,
    ) -> None:
        silent = torch.ones(20 * RATE, dtype=torch.bool)
        silent[6 * RATE : 9 * RATE] = False
        wave = 0.1 * noise(9, 20 * RATE)

        def voices_of(song: torch.Tensor) -> torch.Tensor:
            comes = torch.nn.functional.interpolate(
                (~silent).float()[None, None], song.shape[1]
            )[0, 0]
            return laid_tracks.by_frame(0.5 * song * comes)

        for semitones in (0.0, 4.0):
            spots = laid_tracks.spots_of(voices_of, wave, semitones)
            self.assertEqual((len(spots), spots[0][2]), (1, semitones))
            self.assertTrue(
                abs(spots[0][0] - 6) < 0.6 and abs(spots[0][1] - 9) < 0.6, spots
            )
        track = {
            "name": "slide",
            "sounds": [[0.0, 20.0]],
            "held": [],
            "spots": [[6.0, 9.0, 4.0]],
        }
        kinds = set()
        for seed in range(40):
            row = laid.drawn_piece(
                np.random.default_rng(seed),
                [track],
                [(3.0, True)],
                [(6.0, 11.0)],
                11.0,
                0.0,
            )
            kinds.add(row["kind"])
            if row["kind"] != "through":
                self.assertEqual(row["semitones"], 4.0)
                first, last = (
                    row["at_s"],
                    row["at_s"] + (row["end_s"] - row["begin_s"]) * 2 ** (4 / 12),
                )
                self.assertTrue(first < 9 and last > 6, row)
        self.assertEqual(kinds, {"through", "edge", "alone"})

    def test_what_the_voices_get_of_a_track_is_told_frame_by_frame_of_the_whole_track(
        self,
    ) -> None:

        class Halves(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.weight, self.config = (
                    torch.nn.Parameter(torch.ones(1)),
                    types.SimpleNamespace(window=2 * RATE + 100),
                )

            def song_levels(self, song: torch.Tensor) -> torch.Tensor:
                return song.new_zeros(2, 1, 4)

            def forward(
                self, windows: torch.Tensor, levels: torch.Tensor, starts: torch.Tensor
            ) -> torch.Tensor:
                return torch.stack(
                    [0.5 * windows, *[0 * windows] * (len(STEMS) - 1)], 1
                )

        wave, model = (0.1 * noise(11, 9 * RATE), Halves())
        wave[:, 4 * RATE : 6 * RATE] = 0
        with torch.inference_mode():
            told = laid_tracks.voices_by_frame(model, model, wave)
        torch.testing.assert_close(
            told, 0.25 * laid_tracks.by_frame(wave), rtol=0.001, atol=1e-07
        )

    def test_the_places_that_came_are_kept_and_no_track_fills_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as held:
            asked, out = (
                pathlib.Path(held) / "asked.jsonl",
                pathlib.Path(held) / "places.json",
            )
            row = {"kind": "alone", "band": "another", "gain_db": 3.0, "start_s": 1.5}
            rows = [
                {**row, "song": str(song), "track": track, "comes_s": comes}
                for song in range(9)
                for track in ("left", "right")
                for comes in (0.1, 0.4, 2.0, 1.0)
            ]
            asked.write_text(
                "".join(json.dumps(one) + "\n" for one in rows), encoding="utf-8"
            )
            sizes = []
            for one, of_song in ((["right=left"], 30), ([], 30), ([], 3)):
                laid_tracks.places(
                    types.SimpleNamespace(
                        asked=[asked], out=out, most=2, of_song=of_song, one=one
                    )
                )
                kept = json.loads(out.read_text(encoding="utf-8"))
                sizes.append(
                    (
                        len(kept),
                        max(
                            sum(place["song"] == str(song) for place in kept)
                            for song in range(9)
                        ),
                    )
                )
        self.assertEqual(sizes, [(9, 1), (36, 4), (27, 3)])
        self.assertFalse({"band", "gain_db"} & set(kept[0]))
        self.assertEqual({place["comes_s"] for place in kept}, {2.0, 1.0})


class PlanTests(unittest.TestCase):

    def test_the_options_go_together_as_they_are_told(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        folder = pathlib.Path(held.name)
        table = folder / "tracks.json"
        table.write_text("[]", encoding="utf-8")

        def plan_of(*given):
            return planned(options().parse_args([str(folder / "run"), *given]))

        lent = ("--laid-tracks", "0.3", "--single-tracks", str(table))
        plan = plan_of(
            "--plain", *lent, "--laid-moved", "0.5", "--laid-places", str(table)
        )
        self.assertEqual(
            (plan.laid_tracks, plan.laid_moved, plan.laid_places, plan.single_tracks),
            (0.3, 0.5, pinned_list(table), pinned_list(table)),
        )
        for given, why in (
            (lent, "songs as they are"),
            (("--plain", *lent[:2]), "with --single-tracks"),
            (("--plain", *lent[2:]), "with --single-tracks"),
            (("--plain", "--laid-moved", "0.5"), "go with --laid-tracks"),
            (("--plain", "--laid-tracks", "1.2", *lent[2:]), "chances from 0 to 1"),
        ):
            with self.assertRaisesRegex(SystemExit, why):
                plan_of(*given)


if __name__ == "__main__":
    unittest.main()
