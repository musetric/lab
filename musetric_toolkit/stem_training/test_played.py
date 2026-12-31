from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training import played
from musetric_toolkit.stem_training.played import (
    EVENLY,
    LEAST,
    MOST,
    RATE,
    THERE_AND_BACK,
    beside_told,
    chosen,
    code_alone,
    cut,
    files_of,
    heard_takes,
    itself_told,
    joined,
    kinds_of,
    lost_when_hard,
    one_by_one,
    pieces_told,
    stilled_told,
    takes_of,
    takes_told,
    within,
    within_told,
)
from musetric_toolkit.stem_training.solo_probe import UNTOUCHED
from musetric_toolkit.stem_training.tuning import FINE, HARD, SOFT, cents_of, sung_in

BANDS = ("b1", "b2", "b3")


def heard(path: pathlib.Path) -> torch.Tensor:
    return torch.from_numpy(sf.read(path, dtype="float32", always_2d=True)[0].T)


def take(name: str, kind: str, group: str, moves: float, heard: float, **more) -> dict:
    return {
        "name": name,
        "take": name,
        "where": "densest",
        "kind": kind,
        "group": group,
        "moves": moves,
        "heard": heard,
        "height": 300,
        "line": 0.9,
        "held_s": 3.0,
        "vibrato": moves,
        HARD: None,
        SOFT: None,
        **more,
    }


class TakesTests(unittest.TestCase):
    def test_a_take_used_in_two_pieces_is_one_take_and_joins_them(self) -> None:
        draw = np.random.default_rng(0)
        same, other, third = (0.1 * draw.standard_normal(4800) for _ in range(3))
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for piece, name, wave in (
                ("01_A_vn_fl", "AuSep_1_vn_01_A", same),
                ("01_A_vn_fl", "AuSep_2_fl_01_A", other),
                ("01_A_vn_fl", "AuMix_01_A_vn_fl", same + other),
                ("02_A_vn_vc", "AuSep_1_vn_02_A", 0.5 * same),
                ("03_B_vn", "AuSep_1_vn_03_B", third),
                ("24_C_vn", "AuSep_1_vn_24_C", other),
            ):
                (root / "urmp-sound" / "Dataset" / piece).mkdir(
                    parents=True, exist_ok=True
                )
                sf.write(
                    root / "urmp-sound" / "Dataset" / piece / f"{name}.wav",
                    wave,
                    48000,
                    subtype="FLOAT",
                )
            with mock.patch.object(played, "DATA", root):
                found = {one["name"]: one for one in takes_of(root)}
            self.assertEqual(sorted(found), ["fl-01-2", "vn-01-1", "vn-03-1"])
            self.assertEqual(
                (
                    found["vn-01-1"]["pieces"],
                    found["vn-01-1"]["group"],
                    found["vn-03-1"]["group"],
                ),
                (["01", "02"], "01", "03"),
            )
            self.assertEqual(sorted(files_of(root)[1]), ["01"])

    def test_the_lively_and_the_still_stretch_do_not_overlap(self) -> None:
        notes = [
            [1, 3, 300, 2, False],
            [15, 3, 300, 9, False],
            [31, 3, 300, 5, False],
            [50, 0.5, 300, 40, False],
        ]
        self.assertEqual(
            {
                where: at <= start and start + 3 <= at + 14
                for (where, at), start in zip(
                    chosen(notes, 60).items(), (15, 1), strict=False
                )
            },
            {MOST: True, LEAST: True},
        )
        self.assertEqual(list(chosen(notes[1:2], 60)), [MOST])
        self.assertEqual(chosen(notes[3:], 60), {})

    def test_one_microphone_of_two_is_laid_on_both_ears(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            sound = np.random.default_rng(0).standard_normal((16 * RATE, 2)) * [
                0.01,
                0.1,
            ]
            sf.write(pathlib.Path(folder) / "two.wav", sound, RATE, subtype="FLOAT")
            with (
                mock.patch.object(played, "DATA", pathlib.Path(folder)),
                mock.patch.object(played, "read", heard),
            ):
                both, one = cut("two.wav", 1), cut("two.wav", 1, 1)
        self.assertTrue(np.array_equal(one[0], one[1]))
        self.assertGreater(
            float(one[0] @ both[1] / (one[0].norm() * both[1].norm())), 0.999
        )
        self.assertLess(
            abs(float(one[0] @ both[0] / (one[0].norm() * both[0].norm()))), 0.05
        )

    def test_groups_grow_through_a_third_piece(self) -> None:
        self.assertEqual(
            len(
                set(
                    joined([("a", "b"), ("c", "d"), ("b", "c")], list("abcde")).values()
                )
            ),
            2,
        )


class CountTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(
            mock.patch.object(played, "bands_of_the_probe", lambda: BANDS)
        )

    def test_takes_of_one_instrument_in_one_group_count_once(self) -> None:
        some = [
            take("1", "violin", "x", 10, 0.2),
            take("2", "violin", "x", 10, 0.4),
            take("3", "flute", "x", 10, 0.6),
        ]
        self.assertEqual(
            (one_by_one(some, "heard").round(2).tolist(), kinds_of(some).tolist()),
            ([0.6, 0.3], ["flute", "violin"]),
        )

    def test_a_take_is_set_against_itself(self) -> None:
        some = [
            take(
                f"{name} {where}", "violin", name, moves, heard, take=name, where=where
            )
            for name, more in (("x", 0.2), ("y", 0.4))
            for where, moves, heard in ((MOST, 10, 0.1 + more), (LEAST, 4, 0.1))
        ]
        self.assertIn(
            "| all | 2, 2 | 10.0 | 6.0 | +30.0 ± 10.0 | 2 | 0 |",
            itself_told([*some, take("z", "violin", "z", 9, 0.9)]),
        )

    def test_a_take_counts_only_when_heard_over_every_band(self) -> None:
        rows = [
            {"part": "take", "name": name, "band": band, "way": UNTOUCHED, "heard": 0.3}
            for name, bands in (("1", BANDS), ("2", BANDS[:2]), ("3", BANDS))
            for band in bands
        ]
        self.assertEqual(
            [
                one["name"]
                for one in heard_takes(
                    rows,
                    [
                        take("1", "violin", "x", 10, 0),
                        take("2", "violin", "y", 10, 0),
                        take("3", "violin", "z", 10, 0, held_s=0.5),
                    ],
                )
            ],
            ["1"],
        )

    def test_the_kind_alone_does_not_pass_for_movement(self) -> None:
        some = [
            take(f"{kind}{one}", kind, str(one), base + one % 3, share)
            for kind, base, share in (("violin", 10, 0.5), ("cello", 1, 0.0))
            for one in range(6)
        ]
        self.assertIn("voice +0.00", within_told(some))
        some = [
            take(f"{kind}{one}", kind, str(one), 5 + one, 0.1 * one)
            for kind in ("violin", "cello")
            for one in range(6)
        ]
        self.assertIn("voice +1.00, as much by chance in 0.0%", within_told(some))
        self.assertIn("mean: +30.0 points", within_told(some))

    def test_a_rival_that_says_the_same_takes_it_away(self) -> None:
        kinds, moves = np.array(["a"] * 6 + ["b"] * 6), np.tile(np.arange(6.0), 2)
        self.assertAlmostEqual(within(moves, moves, moves, kinds), 0, places=6)
        self.assertGreater(
            within(moves, moves, np.tile([3.0, 1, 2, 5, 0, 4], 2), kinds), 0.9
        )

    def test_the_tables_tell_moving_from_still(self) -> None:
        some = [
            take("1", "violin", "x", 10, 0.6, **{HARD: 0.1, SOFT: 0.6}),
            take("2", "violin", "y", 9, 0.4, **{HARD: 0.1, SOFT: 0.4}),
            take("3", "violin", "z", 2, 0.1),
            take("4", "violin", "w", 3, 0.1),
        ]
        self.assertIn(
            "| violin | 2, 2 | 2, 2 | 50% | 10% | +40.0 ± 10.0 | 1 | 0 |",
            takes_told(some),
        )
        self.assertIn(
            "50% to 50% to 10%. Hard less untouched -40.0 ± 10.0, soft less untouched"
            " +0.0 ± 0.0",
            stilled_told(some, []),
        )

    def test_still_takes_are_told_beside_the_moving_ones(self) -> None:
        moving = [
            {"kind": "viola", "group": group, "moves": 10, "heard": 0.4, HARD: 0.1}
            for group in "ab"
        ]
        still = [
            {"kind": "viola", "group": group, "moves": 5, "heard": 0.4, HARD: 0.3}
            for group in "ab"
        ]
        winds = [
            {"kind": "trumpet", "group": "a", "moves": 5, "heard": 0.9, HARD: 0.0},
            {"kind": "viola", "group": "c", "moves": 5, "heard": 0.9, HARD: None},
        ]
        told = lost_when_hard(moving + still + winds)
        self.assertIn("| moving | 2, 2 | 40% | 10% | -30.0 ± 0.0 | 75% |", told)
        self.assertIn("| still | 2, 2 | 40% | 30% | -10.0 ± 0.0 | 25% |", told)

    def test_two_networks_are_set_beside_each_other_take_by_take(self) -> None:
        here = [
            take(name, "viola", group, 5, share)
            for name, group, share in (
                ("1", "a", 0.5),
                ("2", "a", 0.3),
                ("3", "b", 0.2),
                ("4", "c", 0.2),
                ("5", "d", 0.9),
            )
        ]
        there = [
            take(name, "viola", group, 5, 0.2)
            for name, group in (("1", "a"), ("2", "a"), ("3", "b"), ("4", "c"))
        ]
        told = beside_told(here, {"other": there})
        self.assertIn("| other | all | 4, 3 | 26.7 | 20.0 | +6.7 ± 6.7 | 2 | 0 |", told)
        self.assertNotIn("trumpet", told)

    def test_the_code_alone_leaves_the_line_as_it_was(self) -> None:
        at = np.arange(4 * 44100) / 44100
        cents = np.array([20, 230, 380, 690])[at.astype(int)]
        turns = 2 * np.pi * np.cumsum(220 * 2 ** (cents / 1200)) / 44100
        tone = 0.1 * sum(np.sin(part * turns) / part for part in range(1, 6))
        made = code_alone(np.stack([tone, tone]))
        steps = np.arange(0.1, 3.9, 0.01)
        apart = {}
        for way, wave in {"itself": np.stack([tone, tone]), **made}.items():
            sung = [run for run in sung_in(wave)[1] if run.voiced]
            apart[way] = np.interp(
                steps,
                np.concatenate([run.marks for run in sung]) / FINE,
                np.concatenate([cents_of(run) for run in sung]),
            )
        apart = {way: line - apart["itself"] for way, line in apart.items()}
        self.assertLess(np.percentile(np.abs(apart[THERE_AND_BACK]), 90), 2)
        self.assertGreater(np.median(apart[EVENLY]), 5)
        self.assertLess(
            np.percentile(np.abs(apart[EVENLY] - np.median(apart[EVENLY])), 90), 2
        )

    def test_pieces_with_shared_takes_count_once(self) -> None:
        rows = [
            {
                "part": "piece",
                "name": name,
                "heard": {
                    "any voice": share,
                    "lead or effects": share,
                    "harmony or backing": 0,
                },
                "loud": 0,
            }
            for name, share in (("01", 0.2), ("02", 0.4), ("03", 0.1))
        ]
        self.assertIn(
            "| any voice | 20.0 ± 10.0 |",
            pieces_told(rows, {"01": "01", "02": "01", "03": "03"}),
        )
