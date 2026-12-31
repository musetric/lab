# ruff: noqa: PLR2004
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training import check_loudness
from musetric_toolkit.stem_training.check_loudness import (
    ALONE,
    AS_IT_IS,
    EDGES_HZ,
    GATED,
    HARD,
    HAZE,
    HELD,
    LOUD_SINGING,
    MOVING,
    NO_RESTS,
    REST,
    SEAMS_HZ,
    WAYS_DB,
    WHISPERING,
    Places,
    after_the_cut,
    against,
    at_step_0,
    at_the_edges,
    at_the_top,
    by_recording,
    counts,
    counts_at_the_top,
    db,
    edges_told,
    even_compressor,
    even_level,
    exact_mask,
    had_of_the_ceiling,
    in_octaves,
    moves_along,
    nearer,
    nothing,
    own_haze,
    power_of,
    read_place,
    restless,
    rests,
    slow_gate,
    summary,
    top_and_seams,
    true_loudness,
    under_singing,
)
from musetric_toolkit.stem_training.noise_hand import taken_by_hand
from musetric_toolkit.stem_training.noise_lesson import BAND, RATE, SOLO, TESTING, VOICE
from musetric_toolkit.stem_training.own_noise import OCTAVES, Own, cells_of
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog


def setUpModule() -> None:
    use_catalog()
    for name, told in (
        ("long_held", check_loudness.LONG_HELD),
        ("of_the_opera", ("Verdi",)),
    ):
        unittest.enterModuleContext(
            mock.patch.object(check_loudness, name, lambda told=told: told)
        )


SMALL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "song_width": 16,
    "song_heads": 2,
    "song_depth": 1,
    "frames": 48,
}


def sung(seconds: int = 12) -> torch.Tensor:
    time = np.arange(seconds * RATE) / RATE
    tone = (
        0.1
        * sum(np.sin(2 * np.pi * 220 * part * time) for part in range(1, 30))
        * (time % 2 < 1.2)
    )
    return torch.from_numpy(np.stack([tone, tone]).astype(np.float32))


def every(wave: torch.Tensor) -> torch.Tensor:
    return torch.ones(len(EDGES_HZ) - 1, 1 + wave.shape[1] // 882, dtype=torch.bool)


def hiss(like: torch.Tensor, loud: float = 0.003) -> torch.Tensor:
    return (
        torch.from_numpy(
            np.random.default_rng(1).standard_normal(like.shape).astype(np.float32)
        )
        * loud
    )


class Bars(unittest.TestCase):

    def setUp(self):
        self.clean = sung()
        self.noise = hiss(self.clean)
        self.true = power_of(self.noise)
        self.steady = self.true.mean(1, keepdim=True).expand_as(self.true)

    def read(self, told: torch.Tensor, counted: torch.Tensor | None = None) -> dict:
        return read_place(
            told,
            self.noise,
            self.clean,
            VOICE,
            every(self.clean) if counted is None else counted,
        )

    def test_the_truth_itself_passes_every_bar(self):
        row = self.read(self.steady)
        self.assertEqual(set(row["off_db"]), {REST, LOUD_SINGING})
        self.assertLess(
            max(abs(value) for part in row["off_db"].values() for value in part), 0.6
        )
        self.assertLess(max(row["by_second_db"]), 0.6)
        self.assertLess(abs(row["at_partials_db"]), 0.7)
        self.assertLess(max(map(abs, row["follows"])), 0.05)

    def test_the_top_and_the_seams_are_read_by_themselves(self):
        whole, hertz = (
            torch.ones(self.true.shape[1], dtype=torch.bool),
            torch.arange(len(self.true)) * RATE / 4096,
        )

        def read(told, top=whole):
            return read_place(
                told, self.noise, self.clean, VOICE, every(self.clean), top=top
            )

        fair = read(self.steady)
        self.assertLess(max(abs(off) for off in (*fair["top"], *fair["seams_db"])), 1.5)
        self.assertEqual((fair["top_touching"], len(fair["top_deep"])), (0, 0))
        cut = read(self.steady * torch.where(hertz < SEAMS_HZ[0], 1.0, 0.01)[:, None])
        self.assertAlmostEqual(cut["seams_db"][0], 20, delta=0.8)
        self.assertLess(max(cut["top"]), -18)
        self.assertEqual(
            (
                read(self.steady, ~whole)["top"],
                read(self.steady, ~whole)["seams_db"][2],
            ),
            ({}, None),
        )
        told = "\n".join(
            top_and_seams(
                [
                    {
                        "person": "a",
                        "sound": "a horn",
                        "way": AS_IT_IS,
                        "under_db": -32.0,
                        **cut,
                    }
                ],
                [
                    {
                        "person": "a",
                        "sound": "a horn",
                        "way": AS_IT_IS,
                        "under_db": -32.0,
                        **fair,
                    }
                ],
            )
        )
        self.assertRegex(
            told,
            (
                "10\\. from 12 to 20 kHz: middle -\\d.* not met for "
                "middle [+-]0.* 0 times two that touch, met"
            ),
        )
        self.assertRegex(
            told,
            (
                "11\\. at 5,512 Hz.*a horn \\+(19|20)\\.\\d for [+-]0\\.\\d "
                "dB; over 3 in a horn"
            ),
        )

    def test_a_hole_at_the_top_counts_as_two_only_when_it_lasts(self):
        whole, moments = (
            torch.ones(self.true.shape[1], dtype=torch.bool),
            torch.arange(self.true.shape[1]) // 10,
        )

        def holed(where):
            return at_the_top(
                self.steady * torch.where(where, 0.25, 1.0),
                self.true,
                power_of(self.clean),
                whole,
            )

        short, long = (holed(moments % 20 == 5), holed(moments % 20 < 2))
        self.assertEqual(short["top_touching"], 0)
        self.assertGreater(
            sum((times for off, times in short["top"].items() if off < -3)), 0
        )
        self.assertGreater(long["top_touching"], 0)

    def test_what_lies_deep_under_the_haze_at_the_top_is_told_apart(self):
        whole, haze = (
            torch.ones(self.true.shape[1], dtype=torch.bool),
            power_of(hiss(self.clean, 0.1)),
        )
        read = at_the_top(self.steady, self.true, haze, whole)
        self.assertEqual(len(read["top"]), 0)
        self.assertGreater(sum(read["top_deep"].values()), 100)

    def test_the_top_counts_only_where_both_reach_it(self):
        own = Own.nothing(cells_of(self.noise.shape[1]))
        self.assertTrue(counts_at_the_top(self.noise, own, RATE).all())
        self.assertFalse(counts_at_the_top(self.noise, own, 16000.0).any())
        loud_above = Own.even(
            np.array([0.0] * (OCTAVES - 1) + [1.0]),
            np.ones(OCTAVES, bool),
            cells_of(self.noise.shape[1]),
        )
        self.assertFalse(counts_at_the_top(self.noise, loud_above, RATE).any())

    def test_what_is_told_too_loud_is_read_as_much_too_loud(self):
        row = self.read(self.steady * 10**0.6)
        for part in row["off_db"].values():
            for value in part:
                self.assertAlmostEqual(value, 6.0, delta=0.7)
        self.assertLess(abs(row["at_partials_db"]), 0.7)

    def test_a_noise_that_takes_the_tones_along_is_found_at_the_partials(self):
        row = self.read(self.steady + 0.01 * power_of(self.clean))
        self.assertGreater(row["at_partials_db"], 6.0)

    def test_a_noise_that_rises_with_the_voice_is_found(self):
        voice = in_octaves(power_of(self.clean))[3]
        row = self.read(self.steady * (1 + voice / voice.mean() * 3))
        self.assertGreater(max(row["follows"]), 0.1)

    def test_an_octave_that_does_not_count_is_not_read(self):
        counted = every(self.clean)
        counted[2] = False
        row = self.read(self.steady, counted)
        self.assertTrue(all(part[2] is None for part in row["off_db"].values()))
        self.assertIsNone(row["by_second_db"][2])

    def test_octaves_over_the_end_of_a_noise_do_not_count(self):
        own = Own.nothing(cells_of(self.noise.shape[1]))
        self.assertTrue(counts(self.noise, own, RATE).all())
        self.assertEqual(
            counts(self.noise, own, 8000.0).any(1).tolist(),
            [high <= 8000 for high in EDGES_HZ[1:]],
        )
        self.assertEqual(counts(self.noise, own, RATE).shape, self.true[:8].shape)

    def test_only_the_moments_that_count_are_read(self):
        counted, told = (every(self.clean), self.steady.clone())
        counted[:, 300:] = False
        told[:, 300:] *= 1000
        row = self.read(told, counted)
        self.assertLess(
            max(abs(value) for part in row["off_db"].values() for value in part), 0.8
        )
        self.assertLess(max(row["by_second_db"]), 0.6)

    def test_the_summary_keeps_every_way_apart(self):
        named = {
            "sound": "a",
            "noise": "b",
            "under_db": -32.0,
            "kind": VOICE,
            "person": "c",
        }
        lines = summary(
            [
                {**named, "way": AS_IT_IS, **self.read(self.steady)},
                {**named, "way": NO_RESTS, **self.read(self.steady * 10)},
                {
                    **named,
                    "under_db": None,
                    "way": AS_IT_IS,
                    "told_under_db": -60.0,
                    "own_under_db": -70.0,
                },
            ]
        )
        apart = {line.split(":")[0]: line for line in lines if not line.startswith(" ")}
        self.assertIn("within 3 in 100%", apart[AS_IT_IS])
        self.assertIn("within 3 in 0%", apart[NO_RESTS])
        self.assertIn("a -60 (-70)", lines[-1])


class Moving(unittest.TestCase):

    def test_a_noise_that_moves_is_told_wholly_by_the_truth_and_not_at_all_by_a_curve_that_stands(  # noqa: E501
        self,
    ):
        clean = sung(20)
        noise = hiss(clean) * restless(clean, np.random.default_rng(3))
        true = power_of(noise)
        whole, none = (
            moves_along(true, true, every(clean)),
            moves_along(rests(noise, VOICE)[0], true, every(clean)),
        )
        self.assertEqual((len(whole), len(none)), (8, 8))
        self.assertLess(max(abs(share - 1) for share in whole), 0.02)
        self.assertLess(max(map(abs, none)), 0.02)
        self.assertGreater(float(even_level(noise, 25).std()), 3.0)

    def test_the_error_and_not_the_noise_itself_is_held_against_the_sound(self):
        clean = sung(20)
        gain = even_compressor(clean, np.random.default_rng(4))
        noise = hiss(clean) * gain
        smooth = power_of(hiss(clean)).mean(1, keepdim=True)
        ducked = smooth * power_of(noise).sum(0) / power_of(hiss(clean)).sum(0)
        held = read_place(
            smooth.expand_as(ducked), noise, clean * gain, VOICE, every(clean)
        )["follows"]
        right = read_place(ducked, noise, clean * gain, VOICE, every(clean))["follows"]
        self.assertGreater(np.median(held), 0.03)
        self.assertLess(abs(np.median(right)), np.median(held) / 2)

    def test_the_gate_shuts_in_the_rests_and_opens_for_the_voice(self):
        clean = sung(12)
        gain = 20 * torch.log10(slow_gate(clean, np.random.default_rng(5)))

        def second(at):
            return float(gain[int(at * RATE)])

        self.assertAlmostEqual(second(4.8), 0.0, delta=0.5)
        self.assertLess(second(5.95), -20.0)


class TheGateThatHolds(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        def at(name, wave):
            return (
                sf.write(
                    Path(folder.name, name), wave.T.numpy(), RATE, subtype="FLOAT"
                ),
                str(Path(folder.name, name)),
            )[1]

        def row(name, wave, kind, **more):
            return {
                "song": name,
                "track": "alone",
                "kind": kind,
                "half": TESTING,
                "person": name,
                "file": at(f"{name}.wav", wave),
                "why": "made for this test",
                "accepted": "made for this test",
                "own_noise_db": [-160.0] * OCTAVES,
                **more,
            }

        self.clean = [
            row(
                "one with rests",
                sung(12) * (torch.arange(12 * RATE) / RATE % 4 < 2),
                SOLO,
            ),
            row("one without", sung(12)[:, : int(1.1 * RATE)].repeat(1, 9), SOLO),
        ]
        self.noises = [
            {
                "noise": f"hiss {name}",
                "person": f"room {name}",
                "kind": "hiss",
                "half": TESTING,
                "file": at(f"hiss {name}.wav", hiss(sung(20))),
                "from": 0.0,
                "to": 20.0,
            }
            for name in "ab"
        ]
        self.whisper = lambda own_db: [
            row(
                "whisper",
                hiss(sung(12), 0.05) * (1 + (sung(12) != 0)),
                WHISPERING,
                own_noise_db=[own_db] * OCTAVES,
            )
        ]

    def drawn(self, breaths: list[dict] | None = None) -> list[tuple]:
        return list(
            Places(
                self.clean, self.noises, breaths or [], torch.device("cpu"), 2, 1
            ).drawn()
        )

    def test_it_draws_the_same_gate_and_differs_in_the_hold_alone(self):
        there = {
            (row["sound"], row["noise"], row["under_db"], row["way"]): (clean, noise)
            for row, clean, noise, *_ in self.drawn()
        }
        held = [place for place in there if place[-1] == HELD]
        self.assertTrue(held)
        for place in held:
            fell, holds = (there[*place[:-1], GATED][1], there[place][1])
            self.assertTrue(bool((holds.abs() >= fell.abs() - 1e-06).all()))
            self.assertGreater(
                float(holds.square().sum()), float(fell.square().sum()) * 1.05
            )

    def test_no_row_of_before_is_moved_by_it(self):
        with_it = [
            (row, noise) for row, _, noise, *_ in self.drawn() if row["way"] != HELD
        ]
        from musetric_toolkit.stem_training import check_loudness  # noqa: PLC0415

        real, check_loudness.HELD_S = (check_loudness.HELD_S, 1000000.0)
        self.addCleanup(setattr, check_loudness, "HELD_S", real)
        without = [(row, noise) for row, _, noise, *_ in self.drawn()]
        self.assertEqual([row for row, _ in with_it], [row for row, _ in without])
        self.assertTrue(
            all(
                (
                    torch.equal(one, other)
                    for (_, one), (_, other) in zip(with_it, without, strict=False)
                )
            )
        )

    def test_a_gate_that_never_shuts_is_no_row(self):
        self.assertEqual(
            {row["sound"] for row, *_ in self.drawn() if row["way"] == HELD},
            {"one with rests, alone"},
        )

    def test_the_noise_alone_is_read_apart_from_the_playing(self):
        _named, clean, noise, _, _, counted, alone, _ = next(
            place for place in self.drawn() if place[0]["way"] == HELD
        )
        true, step = (power_of(noise), RATE // 100)
        frames = alone[
            torch.arange(true.shape[1]).mul(882 // step).clamp(max=len(alone) - 1)
        ]
        off = read_place(true * (1 + 9 * frames), noise, clean, SOLO, counted, alone)[
            "off_db"
        ]
        self.assertAlmostEqual(
            np.median([value for value in off[ALONE] if value is not None]),
            10.0,
            delta=0.1,
        )
        self.assertLess(
            max(value for value in off["playing"] if value is not None), 1.0
        )

    def test_it_is_told_apart_and_decides_nothing(self):
        self.assertNotIn(HELD, HARD)
        self.assertNotIn(HELD, WAYS_DB)
        row = {
            "sound": "bass",
            "person": "one",
            "noise": "a",
            "kind": SOLO,
            "under_db": -32.0,
            "way": GATED,
            "off_db": {"playing": [1.0]},
            "by_second_db": [],
            "moves": [],
            "follows": [0.1],
            "at_partials_db": 1.0,
        }
        held = {
            **row,
            "way": HELD,
            "off_db": {"playing": [2.0], ALONE: [5.0]},
            "follows": [0.9],
            "at_partials_db": 9.0,
        }
        lines = against(
            [row, held],
            [
                row,
                {
                    **held,
                    "off_db": {"playing": [3.0], ALONE: [8.0]},
                    "at_partials_db": 0.0,
                },
            ],
        )
        self.assertEqual(
            [line for line in lines if HELD not in line], against([row], [row])
        )
        self.assertIn(
            f"{HELD}, told only: {ALONE}: middle 5.0 for 8.0",
            next(line for line in lines if HELD in line),
        )
        self.assertTrue(
            any(line.startswith(f"  1. {ALONE}") for line in summary([row, held]))
        )

    def test_the_room_of_a_whisper_is_not_counted_as_its_noise(self):
        def counted(own_db):
            return sum(
                int(place[5].sum())
                for place in self.drawn(self.whisper(own_db))
                if place[0]["kind"] == WHISPERING and place[5] is not None
            )

        self.assertGreater(counted(-160.0), 0)
        self.assertEqual(counted(-20.0), 0)


class Against(unittest.TestCase):

    def rows(
        self, off: float, people: int = 4, way: str = NO_RESTS, kind: str = BAND
    ) -> list[dict]:
        return [
            {
                "sound": f"song {at}",
                "person": f"person {at}",
                "noise": noise,
                "kind": kind,
                "under_db": -32.0,
                "way": way,
                "off_db": {"playing": [off] * 7 + [None]},
                "moves": [],
                "follows": [0.0],
                "at_partials_db": None,
            }
            for at in range(people)
            for noise in "ab"
        ]

    def test_nearer_is_told_in_decibels_octave_by_octave(self):
        found = nearer(
            *(
                [
                    ((row["sound"], row["noise"], octave), row["person"], abs(value))
                    for row in rows
                    for octave, value in enumerate(row["off_db"]["playing"])
                    if value is not None
                ]
                for rows in (self.rows(-2.0), self.rows(3.0))
            )
        )
        self.assertEqual(
            (
                found["ours"],
                found["theirs"],
                found["octaves"],
                found["people"],
                found["ahead"],
                found["decides"],
            ),
            (2.0, 3.0, 56, 4, 4, True),
        )

    def test_two_people_or_few_octaves_decide_nothing(self):
        self.assertIn("told only", against(self.rows(1.0, 2), self.rows(2.0, 2))[1])
        self.assertIn("decides", against(self.rows(1.0), self.rows(2.0))[1])

    def test_the_middle_is_told_by_itself_or_as_not_known(self):
        def off(rows, values):
            return [{**row, "off_db": {"playing": values}} for row in rows]

        ours, theirs = (
            off(self.rows(0.0), [1.0] * 4 + [5.0, 5.0, 1.0, None]),
            off(self.rows(0.0), [2.0] * 7 + [None]),
        )
        self.assertIn("+1.0 dB nearer, with", against(ours, theirs)[1])
        self.assertIn(
            "not known from 1 to 4 kHz, 16 octaves of 4 people",
            against(ours, theirs)[1],
        )
        many = (
            [
                {**row, "noise": f"{row['noise']} {at}"}
                for at in range(4)
                for row in ours
            ],
            [
                {**row, "noise": f"{row['noise']} {at}"}
                for at in range(4)
                for row in theirs
            ],
        )
        self.assertIn("from 1 to 4 kHz -3.0 dB nearer", against(*many)[1])

    def test_bands_without_rests_have_a_line_of_their_own(self):
        lines = {
            line.split(":")[0]: line
            for line in against(
                self.rows(1.0) + self.rows(4.0, kind=VOICE),
                self.rows(2.0) + self.rows(2.0, kind=VOICE),
            )
        }
        self.assertIn("+1.0 dB nearer", lines[f"{NO_RESTS}, band"])
        self.assertIn("-2.0 dB nearer", lines[f"{NO_RESTS}, voice"])
        self.assertIn("nothing read", lines[f"{NO_RESTS}, solo"])
        self.assertIn("nothing read", lines[MOVING])

    def test_noise_under_singing_is_told_by_its_loudness_beside_what_the_lesson_asked_for(  # noqa: E501
        self,
    ):
        def rows(off):
            return [
                {**row, "under_db": level, "off_db": {LOUD_SINGING: [off + at]}}
                for at, level in enumerate((-32.0, -52.0))
                for row in self.rows(0.0, kind=VOICE)
            ]

        counted = {
            "by the loudness of the noise": {
                VOICE: {"-40 to -30 dB": [0.5, 9]},
                "mix": {"-60 to -50 dB": [0.04, 3]},
            }
        }
        lines = under_singing(rows(1.0), rows(3.0), counted)
        self.assertEqual(len(lines), 3)
        self.assertIn(
            (
                "noise at -32 dB: middle 1.0 for 3.0, 8 octaves of 4 "
                "people; the lesson asked for it under a voice alone "
                "50%, a voice with instruments never of the time"
            ),
            lines[1],
        )
        self.assertIn(
            (
                "noise at -52 dB: middle 2.0 for 4.0, 8 octaves of 4 "
                "people; the lesson asked for it under a voice alone "
                "never, a voice with instruments 4% of the time"
            ),
            lines[2],
        )
        self.assertTrue(
            under_singing(rows(1.0))[1].endswith("middle 1.0, 8 octaves of 4 people")
        )
        self.assertEqual(under_singing(self.rows(1.0)), [])

    def test_what_is_left_of_a_voices_own_noise_stands_beside_it(self):
        self.assertIn(
            "song 1 31, song 0 45",
            own_haze(
                [
                    {**row, HAZE: {"song 0": 45.4, "song 1": 30.9}[row["sound"]]}
                    for row in self.rows(1.0, 2)
                ]
            )[0],
        )
        self.assertEqual(own_haze(self.rows(1.0)), [])


class AfterTheCut(unittest.TestCase):

    def setUp(self):
        self.clean = sung()
        self.noise = hiss(self.clean)

    def test_the_noise_itself_leaves_the_sound_as_it_was(self):
        row = after_the_cut(self.noise, self.noise, self.clean, every(self.clean))
        self.assertLess(max(row["after_db"][2:]), -100)
        self.assertEqual(max(map(abs, row["stays_db"][2:])), 0.0)

    def test_where_nothing_is_taken_all_the_noise_stays(self):
        _, _, taken = nothing(self.clean + self.noise)
        self.assertEqual(float(taken.abs().max()), 0.0)
        none, half = (
            after_the_cut(part, self.noise, self.clean, every(self.clean))["after_db"]
            for part in (taken, 0.5 * self.noise)
        )
        for all_of_it, left in zip(none[2:], half[2:], strict=False):
            self.assertAlmostEqual(all_of_it - left, 6.02, delta=0.05)

    def test_an_exact_mask_is_better_than_nothing_and_than_the_hand(self):
        noise, sound, _ = true_loudness(self.clean, VOICE, self.noise, self.clean)
        whole = self.clean + self.noise
        ways = (
            nothing(whole)[2],
            taken_by_hand(whole, noise, sound),
            exact_mask(whole, VOICE, self.noise, self.clean)[2],
        )
        none, hand, exact = (
            np.array(
                after_the_cut(taken, self.noise, self.clean, every(self.clean))[
                    "after_db"
                ][2:]
            )
            for taken in ways
        )
        self.assertGreater(float(np.median(none - exact)), 1.0)
        self.assertGreater(float(np.median(hand - exact)), 0.0)

    def test_what_was_had_is_told_against_what_a_mask_can(self):
        none, ours, most = (
            [
                {
                    "sound": "horn",
                    "noise": "a",
                    "kind": SOLO,
                    "under_db": -42.0,
                    "way": NO_RESTS,
                    "after_db": [level] * 7 + [None],
                },
                {"sound": "horn", "noise": "a", "under_db": None, "way": AS_IT_IS},
            ]
            for level in (-30.0, -33.0, -34.0)
        )
        self.assertIn(
            f"{SOLO}, horn, {NO_RESTS}: gains 3.0 of 4.0 dB that an exact mask can, 75%, 7 octaves",  # noqa: E501
            had_of_the_ceiling(ours, none, most),
        )

    def test_what_is_taken_of_the_sound_is_told_as_lost(self):
        row = after_the_cut(
            self.noise + 0.5 * self.clean, self.noise, self.clean, every(self.clean)
        )
        for value, stays in zip(row["after_db"][2:], row["stays_db"][2:], strict=False):
            self.assertAlmostEqual(value, -6.0, delta=0.1)
            self.assertAlmostEqual(stays, -3.0, delta=0.1)

    def test_each_instrument_has_its_line_and_the_opera_stands_apart(self):
        rows = [
            [
                {
                    "sound": sound,
                    "person": person,
                    "noise": "a",
                    "kind": kind,
                    "under_db": -42.0,
                    "way": NO_RESTS,
                    "off_db": {"playing": [level] * 8},
                }
                for sound, person, kind in (
                    ("horn", "Verdi_HO4", SOLO),
                    ("bass", "Mr_Yesterday", SOLO),
                    ("she", "Verdi_Soprano_Lirico", VOICE),
                )
            ]
            for level in (1.0, 3.0)
        ]
        lines = by_recording(
            *(
                [
                    *here,
                    {
                        "sound": "horn",
                        "person": "Verdi_HO4",
                        "kind": SOLO,
                        "under_db": None,
                        "way": AS_IT_IS,
                    },
                ]
                for here in rows
            )
        )
        self.assertEqual(
            [line.strip().split(":")[0] for line in lines[1:]],
            [
                "horn, of the opera",
                "bass, outside the opera",
                "all of the opera",
                "all outside the opera",
            ],
        )
        self.assertIn("without rests 1.0 for 3.0 (8)", lines[2])

    def test_less_error_is_told_as_better(self):
        rows = [
            [
                {
                    "sound": str(person),
                    "person": str(person),
                    "noise": "a",
                    "kind": VOICE,
                    "under_db": -42.0,
                    "way": NO_RESTS,
                    "off_db": {},
                    "follows": [],
                    "moves": [],
                    "at_partials_db": None,
                    "after_db": [level] * 8,
                    "stays_db": [0.0] * 8,
                }
                for person in range(7)
            ]
            for level in (-40.0, -37.0)
        ]
        (line,) = [line for line in against(*rows) if "the error under" in line]
        self.assertIn("+3.0 dB better, with 7 of 7 people, 56 octaves", line)
        self.assertNotIn("told only", line)

    def test_the_hand_with_the_true_loudness_takes_the_noise_and_leaves_the_voice(self):
        noise, sound, _ = true_loudness(self.clean, VOICE, self.noise, self.clean)
        taken = taken_by_hand(self.clean + self.noise, noise, sound)
        self.assertLess(
            float((self.noise - taken).square().mean() / self.noise.square().mean()),
            0.7,
        )
        self.assertEqual(taken.shape, self.clean.shape)
        self.assertLess(
            float(
                taken_by_hand(self.clean, noise * 0, sound).square().mean()
                / self.clean.square().mean()
            ),
            1e-06,
        )


class Edges(unittest.TestCase):

    def setUp(self):
        time = np.arange(12 * RATE) / RATE
        self.sings = torch.from_numpy((time % 3 > 1.5).astype(np.float32))
        self.clean = (
            0.2
            * torch.sin(2 * np.pi * 300 * torch.from_numpy(time).float()).expand(2, -1)
            * self.sings
        )
        self.noise = 0.001 * torch.from_numpy(
            np.random.default_rng(4).standard_normal((2, len(time))).astype(np.float32)
        )

    def test_what_stays_is_held_against_the_noise_that_was_there(self):
        for share, level in ((0.0, 0.0), (0.9, -20.0)):
            found = at_the_edges(share * self.noise, self.noise, self.clean)
            self.assertEqual((len(found["before_db"]), len(found["behind_db"])), (4, 3))
            self.assertLess(
                max(
                    abs(value - level)
                    for value in found["before_db"] + found["behind_db"]
                ),
                0.5,
            )
            self.assertLess(max(found["step_db"]), 0.5)

    def test_noise_that_ends_a_moment_after_the_word_is_a_step(self):
        late = torch.from_numpy(
            (np.arange(self.noise.shape[1]) / RATE % 3 > 0.2).astype(np.float32)
        )
        found = at_the_edges(
            self.noise * (1 - self.sings) * late * 0.997, self.noise, self.clean
        )
        self.assertGreater(min(found["behind_db"]), -4.0)
        self.assertGreater(min(found["step_db"]), 25.0)

    def test_the_hand_that_knows_the_truth_keeps_the_edges_clear(self):
        noise, sound, _ = true_loudness(self.clean, VOICE, self.noise, self.clean)
        found = at_the_edges(
            taken_by_hand(self.clean + self.noise, noise, sound), self.noise, self.clean
        )
        self.assertLess(np.median(found["before_db"] + found["behind_db"]), -15.0)
        self.assertLess(max(found["before_db"] + found["behind_db"]), -10.0)

    def test_the_line_names_both_numbers_and_the_people(self):
        row = {
            "kind": VOICE,
            "way": AS_IT_IS,
            "before_db": [-20.0],
            "behind_db": [-16.0, -12.0],
            "step_db": [9.0, 11.0],
        }
        (line,) = edges_told([{**row, "person": "a"}, {**row, "person": "b"}])
        self.assertIn("behind: middle -14.0, worst twentieth -12.0 dB, 4 edges", line)
        self.assertIn("2 people", line)


class Told(unittest.TestCase):

    def test_a_network_that_has_learned_nothing_is_the_curve_itself(self):
        wave = sung(12) + hiss(sung(12))
        self.assertLess(
            float(
                (
                    db(at_step_0(torch.device("cpu"))(wave, VOICE)[0])
                    - db(rests(wave, VOICE)[0])
                )[2:, 2:-2]
                .abs()
                .max()
            ),
            0.1,
        )


if __name__ == "__main__":
    unittest.main()
