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

from musetric_toolkit.stem_training import (
    reading,
    single_tracks,
    standing_voices,
    train,
)
from musetric_toolkit.stem_training.examples import FULL, Example, Examples, Recipe
from musetric_toolkit.stem_training.reading import (
    EVERY,
    MOST_CENTS,
    ahead_of,
    movement,
    read_ahead,
)
from musetric_toolkit.stem_training.song_unet import RATE, STEMS, SongUNet
from musetric_toolkit.stem_training.stem_loss import DEMANDS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.test_training import SMALL, made_examples
from musetric_toolkit.stem_training.train import (
    BAND,
    Plan,
    Pool,
    options,
    pinned_list,
    planned,
    rows_of,
)

setUpModule = use_catalog

WINDOW, LENGTH, STEPS = (2 * RATE, 30 * RATE, 30)
PLAN = Plan(1, [], True, 8, 1, 4, 6, 0.0001, 1, 3, 1, different=True)
LEVELS = SongUNet(SMALL).song_levels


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
                ({"name": "flute", "near": [[0.0, 30.0]]}, self.track(number))
            ]
            for number in range(12)
            if number != 7
        }

    def track(self, number: int) -> torch.Tensor:
        return (
            (
                0.05
                * torch.randn(
                    2, LENGTH, generator=torch.Generator().manual_seed(100 + number)
                )
                * FULL
            )
            .round()
            .to(torch.int16)
        )

    def plain(self, index: int, *_) -> Example:
        stems = (
            0.1
            * torch.randn(
                len(STEMS), 2, LENGTH, generator=torch.Generator().manual_seed(index)
            )
            * torch.linspace(1, 2, LENGTH)
        )
        stems[BAND] += self.track(index) / FULL
        return Example(
            str(index),
            stems,
            torch.ones(len(DEMANDS)),
            dict(self.notes),
            noise=0.3 * stems[BAND],
        )

    def window_start(
        self, example: Example, window: int, draw: np.random.Generator
    ) -> int:
        return int(draw.integers(LENGTH - window))

    tracks_near, track_in, as_in_band = (
        Examples.tracks_near,
        Examples.track_in,
        Examples.as_in_band,
    )


class ReadingTests(unittest.TestCase):

    def test_what_is_read_as_it_stands_is_the_same_and_what_is_read_faster_is_the_wave_from_there(  # noqa: E501
        self,
    ) -> None:
        draw = np.random.default_rng(1)
        cents = movement(WINDOW, draw)
        ahead, at = (ahead_of(cents), np.arange(WINDOW))
        tones = [
            torch.tensor(np.sin(2 * np.pi * hertz * at / RATE), dtype=torch.float32)
            for hertz in (220, 3000, 15000)
        ]
        wave = torch.stack(tones)
        torch.testing.assert_close(
            read_ahead(wave, np.zeros_like(ahead)), wave, rtol=0, atol=1e-06
        )
        there = at + np.interp(at, np.arange(len(ahead)) * EVERY, ahead)
        wanted = torch.tensor(
            np.stack(
                [
                    np.sin(2 * np.pi * hertz * there / RATE)
                    for hertz in (220, 3000, 15000)
                ]
            ),
            dtype=torch.float32,
        )
        torch.testing.assert_close(
            read_ahead(wave, ahead)[:, 50:-50], wanted[:, 50:-50], rtol=0, atol=0.001
        )

    def test_a_movement_begins_and_ends_in_place_and_goes_no_further_than_two_half_tones(  # noqa: E501
        self,
    ) -> None:
        away, wide = ([], [])
        for seed in range(60):
            cents = movement(11 * RATE, np.random.default_rng(seed))
            ahead = ahead_of(cents)
            self.assertEqual(len(cents), 11 * RATE // EVERY + 1)
            self.assertLess(max(abs(ahead[0]), abs(ahead[-1])), 1e-06)
            self.assertTrue((np.diff(ahead) > -EVERY / 2).all())
            away.append(np.abs(ahead).max() / RATE)
            wide.append(np.sqrt(np.square(cents - cents.mean()).mean()))
            self.assertLessEqual(np.abs(cents).max(), MOST_CENTS)
        self.assertLess(max(away), 0.04)
        self.assertTrue(min(wide) < 25 and 40 < max(wide) < 90)

    def test_the_pace_of_the_shaking_is_drawn_anew(self) -> None:
        fastest = []
        for seed in range(40):
            cents = movement(11 * RATE, np.random.default_rng(seed))
            pull = np.abs(np.fft.rfft((cents - cents.mean()) * np.hanning(len(cents))))
            hertz = np.fft.rfftfreq(len(cents), 1 / reading.STEPS)
            fastest.append(
                hertz[(hertz > 3.5) & (hertz < 9)][
                    pull[(hertz > 3.5) & (hertz < 9)].argmax()
                ]
            )
        self.assertTrue(
            min(fastest) < 5 and max(fastest) > 7 and (np.std(fastest) > 0.7)
        )


class ShakenBandsTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)
        self.table = self.folder / "tracks.json"
        self.table.write_text(
            json.dumps([{"song": "3", "band": "band 3", "tracks": [{}]}]),
            encoding="utf-8",
        )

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
                pool.shaken,
                {example.song: example for example, _ in pool.slots},
            )

    def as_heard(self, new, index: int, told: dict) -> None:
        start, song = (int(new[1][2][index]), new[3][told["song"]].stems.float())
        song[:, :, start : start + WINDOW] = new[1][0][index]
        torch.testing.assert_close(
            new[1][1][index], LEVELS(song.sum(0)), rtol=0, atol=0.002
        )

    def test_the_band_of_a_share_moves_and_all_else_stays(self) -> None:
        moved, windows, alone = (0, 0, 0)
        for usual, new in zip(
            self.steps(self.pool()),
            self.steps(self.pool(shaken_bands=0.5, shaken_alone=0.2)),
            strict=True,
        ):
            self.assertEqual((usual[0], usual[2]), (new[0], []))
            for old_part, new_part in zip(usual[1][2:5], new[1][2:5], strict=True):
                self.assertTrue(torch.equal(old_part, new_part))
            for index, told in enumerate(new[2]):
                windows += 1
                old, now = (usual[1][0][index], new[1][0][index])
                if "cents" not in told:
                    self.assertTrue(
                        torch.equal(old, now)
                        and torch.equal(usual[1][1][index], new[1][1][index])
                    )
                    continue
                moved += 1
                self.assertNotIn("track", told)
                alone += "alone" in told
                self.assertTrue(
                    torch.equal(now[:BAND], old[:BAND] * ("alone" not in told))
                )
                self.assertGreater(
                    float((now[BAND] - old[BAND]).norm() / old[BAND].norm()), 0.5
                )
                self.assertAlmostEqual(
                    float(now[BAND].norm() / old[BAND].norm()), 1, delta=0.05
                )
                self.as_heard(new, index, told)
        self.assertAlmostEqual(moved / windows, 0.5, delta=0.12)
        self.assertAlmostEqual(alone / moved, 0.2, delta=0.15)

    def test_one_instrument_moves_and_the_rest_of_the_band_stands(self) -> None:
        singly = 0
        self.enterContext(mock.patch.object(train, "TRACK_LEAST_S", 1.0))
        for usual, new in zip(
            self.steps(self.pool()),
            self.steps(
                self.pool(shaken_tracks=0.7, single_tracks=pinned_list(self.table))
            ),
            strict=True,
        ):
            for index, told in enumerate(new[2]):
                if "track" not in told:
                    continue
                singly += 1
                self.assertNotEqual(told["song"], "7")
                example, start = (new[3][told["song"]], int(new[1][2][index]))
                track = (
                    MadeExamples()
                    .track(int(told["song"]))[:, start : start + WINDOW]
                    .float()
                    / FULL
                    / example.loud
                )
                old, now = (usual[1][0][index], new[1][0][index])
                self.assertTrue(torch.equal(now[:BAND], old[:BAND]))
                rest, moves = (old[BAND] - track, now[BAND] - (old[BAND] - track))
                self.assertLess(
                    abs(float((rest * moves).sum() / (rest.norm() * moves.norm()))),
                    0.05,
                )
                self.assertAlmostEqual(
                    float(moves.norm() / track.norm()), 1, delta=0.05
                )
                self.assertGreater(float((moves - track).norm() / track.norm()), 0.5)
                self.as_heard(new, index, told)
        self.assertAlmostEqual(singly / (4 * STEPS), 0.7 * 11 / 12, delta=0.12)

    def test_over_a_strange_band_the_whole_of_it_moves(self) -> None:
        self.enterContext(mock.patch.object(train, "TRACK_LEAST_S", 1.0))
        for _, _, shaken, _ in self.steps(
            self.pool(
                MadeExamples(band="another"),
                shaken_bands=1.0,
                shaken_tracks=1.0,
                single_tracks=pinned_list(self.table),
            ),
            5,
        ):
            self.assertEqual(
                {(told["band"], "track" in told, "cents" in told) for told in shaken},
                {("another", False, True)},
            )

    def test_the_noise_of_the_band_moves_with_it(self) -> None:
        for _, (stems, *_, (noise, _)), shaken, _ in self.steps(
            self.pool(
                shaken_bands=1.0,
                shaken_tracks=1.0,
                single_tracks=pinned_list(self.table),
                noise=0.5,
            ),
            5,
        ):
            self.assertEqual(
                {"track" in told or "cents" not in told for told in shaken}, {False}
            )
            torch.testing.assert_close(noise, 0.3 * stems[:, BAND], rtol=0, atol=0.003)

    def test_a_second_voice_lies_over_a_band_that_moves(self) -> None:
        places = self.folder / "leads.json"
        places.write_text(
            json.dumps(
                [
                    {
                        "song": str(number),
                        "lead": str(number),
                        "places": [[3.0 * row, [-8.0, 4.0, 11.0]] for row in range(9)],
                    }
                    for number in range(12)
                ]
            ),
            encoding="utf-8",
        )
        both = 0
        for new in self.steps(
            pool := self.pool(
                shaken_bands=0.5,
                shaken_alone=0.2,
                second_leads=0.5,
                second_places=pinned_list(places),
            )
        ):
            for index, (told, second) in enumerate(
                zip(new[2], pool.seconds, strict=False)
            ):
                both += "cents" in told and "lag_s" in second
                self.assertFalse("alone" in told and "lag_s" in second)
                self.as_heard(new, index, told)
        self.assertGreater(both, 10)

    def test_a_track_sounds_long_enough_and_is_narrowed_and_as_loud_as_its_band(
        self,
    ) -> None:
        examples = MadeExamples()
        examples.tracks = {
            "1": [
                ({"name": "early", "near": [[0.0, 4.0]]}, examples.track(1)),
                (
                    {"name": "twice", "near": [[2.0, 3.0], [5.0, 7.0]]},
                    examples.track(2),
                ),
            ]
        }
        example = Example(
            "1", torch.zeros(1), torch.zeros(1), {"band_width": 0.0}, loud=2.0
        )

        def names(start, least):
            return [
                row["name"]
                for row, _ in examples.tracks_near(
                    example, start * RATE, 6 * RATE, least
                )
            ]

        self.assertEqual(
            (names(0, 3), names(1, 3), names(2, 3), names(8, 0.1)),
            (["early"], ["early", "twice"], ["twice"], []),
        )
        there = examples.track_in(example, examples.track(1), LENGTH - RATE, WINDOW)
        self.assertTrue(
            torch.equal(there[0], there[1]) and float(there[:, RATE:].abs().max()) == 0
        )
        torch.testing.assert_close(
            there[0, :RATE],
            examples.track(1)[:, -RATE:].float().mean(0) / FULL / 2,
            rtol=0,
            atol=1e-06,
        )


class StillVoicesTests(unittest.TestCase):

    def pool(self, **changes) -> Pool:
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"),
            {"song": "made", "dry": True},
            Recipe(),
        )
        self.copies = {
            stem: (
                0.1
                * torch.randn(
                    2,
                    examples.audio[0]["dry_lead"].shape[1],
                    generator=torch.Generator().manual_seed(seed),
                )
                * FULL
            )
            .round()
            .to(torch.int16)
            for seed, stem in enumerate(("dry_lead", "backing", "room 0"))
        }
        examples.still = [
            {
                "dry_lead": {
                    "dry_lead": self.copies["dry_lead"],
                    "room 0": self.copies["room 0"],
                },
                "backing": {"backing": self.copies["backing"]},
            }
        ]
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean()[None],
            config=types.SimpleNamespace(window=2 * RATE),
        )
        return Pool(
            examples,
            model,
            replace(PLAN, pool=1, different=False, placed=0.5, **changes),
        )

    def test_each_voice_is_its_still_copy_by_its_own_chance_and_keeps_its_role(
        self,
    ) -> None:
        usual, still, seen = (
            self.pool(),
            self.pool(still_voices=0.4),
            {"dry_lead": 0, "backing": 0},
        )
        for step in range(60):
            before, after = (usual.fill(step), still.fill(step))
            names = after.pop("still", [])
            self.assertEqual(before, after)
            old, new = (usual.slots[0][0], still.slots[0][0])
            self.assertTrue(
                torch.equal(usual.batch(step)[2], still.batch(step)[2])
                and torch.equal(old.weights, new.weights)
            )
            for stem in seen:
                seen[stem] += stem in names
                one, other = (
                    example.stems[STEMS.index(stem)].float() * example.loud
                    for example in (old, new)
                )
                alike = float((one * other).sum() / (one.norm() * other.norm()))
                (
                    self.assertGreater(1 - alike, 0.9)
                    if stem in names
                    else self.assertGreater(alike, 0.999)
                )
            torch.testing.assert_close(
                new.stems[BAND].float() * new.loud,
                old.stems[BAND].float() * old.loud,
                rtol=0,
                atol=0.002,
            )
        self.assertTrue(all(0.2 < count / 60 < 0.6 for count in seen.values()))

    def test_the_recorded_room_of_a_lead_goes_with_it(self) -> None:
        examples = self.pool().examples
        lead = examples.plain(0, stilling=np.random.default_rng(1), still_voices=1.0)
        self.assertEqual(
            (lead.notes["still"], float(lead.stems[STEMS.index("fx")].abs().max())),
            (["dry_lead", "backing"], 0.0),
        )
        examples.songs[0]["rooms"] = [{}]
        examples.audio[0]["room 0"] = examples.audio[0]["dry_lead"]
        there = examples.plain(0, stilling=np.random.default_rng(1), still_voices=1.0)
        length = self.copies["room 0"].shape[1]
        torch.testing.assert_close(
            there.stems[STEMS.index("fx"), :, :length],
            self.copies["room 0"].float() / FULL,
            rtol=0,
            atol=0.0001,
        )


class ToolsTests(unittest.TestCase):

    def test_a_trembling_voice_that_slides_between_notes_stands_on_each_of_them_and_stays_in_time(  # noqa: E501
        self,
    ) -> None:
        at = np.arange(12 * RATE) / RATE
        note = np.interp(at % 3, [0, 1.4, 1.6, 2.9, 3.0], [0, 0, 400, 400, 0])
        cents = note + 60 * np.sin(2 * np.pi * 5.3 * at)
        turned = 2 * np.pi * np.cumsum(220 * 2 ** (cents / 1200)) / RATE
        voice = (
            np.sum([np.sin(number * turned) / number for number in range(1, 8)], axis=0)
            * 0.1
            * (at % 3 < 2.8)
        )
        ahead, told = standing_voices.stilled(
            np.stack((voice, voice)).astype(np.float32)
        )
        self.assertLess(told["near_before"], 0.35)
        self.assertGreater(told["near_after"], 0.9)
        self.assertLess(told["away_ms"], 15)
        self.assertTrue(
            np.isfinite(ahead).all() and (np.diff(ahead) > -EVERY / 2).all()
        )

    def test_what_has_no_clear_pitch_gets_no_copy(self) -> None:
        ahead, told = standing_voices.stilled(
            np.random.default_rng(1).standard_normal((2, 5 * RATE)).astype(np.float32)
            * 0.1
        )
        self.assertIsNone(ahead)
        self.assertLess(told["clear"], 0.1)

    def test_two_sides_of_one_instrument_are_one_and_its_passages_are_joined(
        self,
    ) -> None:
        self.assertEqual(
            single_tracks.together(
                [
                    "a/solo_l.wav",
                    "a/solo_r.wav",
                    "a/solo_harmony.wav",
                    "a/Tree5.L.wav",
                    "a/Tree5.R.wav",
                ]
            ),
            {
                "solo": ["a/solo_l.wav", "a/solo_r.wav"],
                "solo_harmony": ["a/solo_harmony.wav"],
                "Tree5": ["a/Tree5.L.wav", "a/Tree5.R.wav"],
            },
        )
        self.assertEqual(
            single_tracks.passages(np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0], bool)),
            [[0.0, 2.5]],
        )


class PlanTests(unittest.TestCase):

    def test_the_options_go_together_as_they_are_told(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        folder = pathlib.Path(held.name)
        tracks, copies = (folder / "tracks.json", folder / "copies.json")
        tracks.write_text(
            json.dumps([{"song": "3", "band": "band 3", "tracks": [{}]}]),
            encoding="utf-8",
        )
        copies.write_text("{}", encoding="utf-8")

        def plan_of(*given):
            return planned(options().parse_args([str(folder / "run"), *given]))

        singly, still = (
            ("--shaken-tracks", "0.5", "--single-tracks", str(tracks)),
            ("--still-voices", "0.2", "--still-copies", str(copies)),
        )
        plan = plan_of(
            "--plain",
            "--shaken-bands",
            "0.25",
            "--shaken-alone",
            "0.2",
            *singly,
            *still,
        )
        self.assertEqual(
            (
                plan.shaken_bands,
                plan.shaken_tracks,
                plan.shaken_alone,
                plan.single_tracks,
                plan.still_voices,
                plan.still_copies,
            ),
            (0.25, 0.5, 0.2, pinned_list(tracks), 0.2, pinned_list(copies)),
        )
        for given, why in (
            (("--shaken-bands", "0.2"), "songs as they are"),
            (still, "songs as they are"),
            (("--plain", "--shaken-bands", "1.2"), "chances from 0 to 1"),
            (("--plain", "--shaken-alone", "0.2"), "goes with --shaken-bands"),
            (("--plain", *singly[:2]), "with --single-tracks"),
            (("--plain", *still[:2]), "go together"),
        ):
            with self.assertRaisesRegex(SystemExit, why):
                plan_of(*given)
        songs = MadeExamples().songs
        self.assertEqual(
            [
                song["song"]
                for song, _ in rows_of(
                    songs,
                    plan.single_tracks,
                    "--single-tracks",
                    ("instrumental",),
                    "band",
                )
            ],
            ["3"],
        )
        with self.assertRaisesRegex(
            SystemExit, "another band than this list has in 3$"
        ):
            rows_of(
                [{**songs[3], "stems": {"instrumental": {"sha256": "other"}}}],
                plan.single_tracks,
                "--single-tracks",
                ("instrumental",),
                "band",
            )


if __name__ == "__main__":
    unittest.main()
