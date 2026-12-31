from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest
from dataclasses import asdict, fields
from unittest import mock

from musetric_toolkit.stem_training import mark as marks_of
from musetric_toolkit.stem_training import train
from musetric_toolkit.stem_training.mark import (
    NEVER_FALLS,
    NOT_OF_A_FALL,
    fall_of,
    new_singers,
    of_falls,
    rows_for,
    told,
    turned,
)
from musetric_toolkit.stem_training.train import Plan, options, planned

PLAN = {
    "steps": 180_000,
    "songs": [],
    "plain": False,
    "width": 64,
    "heads": 8,
    "batch": 4,
    "pool": 6,
    "rate": 3e-4,
    "warmup": 100,
    "seed": 1,
    "kept_every": 10_000,
    "without": ["c07"],
    "shape": {"depth": 8},
    "recipe": {"placed": 0.5},
    "optimiser": "muon",
    "whose": 0.3,
    "together": 1.0,
}
OF_THE_FALL = {"begin", "steps", "kept_every", "warmup", "seed", "rate"}
UNLIKE_THE_DEFAULT = {
    "songs": ["a01", "a02", "c07"],
    "plain": True,
    "width": 48,
    "heads": 4,
    "batch": 3,
    "pool": 5,
    "without": ["a02"],
    "shape": {"depth": 2, "noise": True},
    "recipe": {"placed": 0.25, "guests": "heavy"},
    "demands": {"lead": 2.0},
    "waveform": 0.1,
    "optimiser": "muon",
    "whose": 0.3,
    "together": 1.0,
    "heard_floor": 0.2,
    "noise": 0.5,
    "noise_most": 0.4,
    "noise_by": "known",
    "highs": 1.0,
    "placed": 0.5,
    "narrow_band": 0.25,
    "held_windows": 0.125,
    "cells": 0.75,
    "strange_bands": 0.2,
    "strange_softer": 3.0,
    "heavy_list": "round-22",
    "heavy_bands": 0.25,
    "heavy_softer": 8.0,
    "different": True,
    "effects": 0.5,
    "moved_bands": 0.5,
    "softer_voices": 0.5,
    "softer_by": 12.0,
    "second_leads": 0.5,
    "second_alone": 0.1,
    "shaken_bands": 0.25,
    "shaken_tracks": 0.6,
    "shaken_alone": 0.2,
    "still_voices": 0.2,
    "held_authors": train.IN_SHORT_RUNS,
}
WITHOUT_THE_REST = (
    {
        "laid_tracks": 0.5,
        "laid_moved": 0.75,
        "laid_places": [],
        "noise": 0.0,
        "noise_most": 0.0,
        "moved_bands": 0.0,
        "moved_places": {},
    },
    {
        "clean_words": {},
        "guest_list": {"heavy": []},
        "noise_bank": {},
        "recipe": {"noise": 0.3, "guests": "heavy"},
        "noises": {},
        "still_voices": 0.0,
        "still_copies": {},
        "heavy_list": "",
        "heavy_bands": 0.0,
        "heavy_softer": 0.0,
    },
)
PINNED = ("laid_places", "clean_words", "guest_list", "noise_bank")


def mark(
    step: int,
    instrumental: float,
    urmp: float = 5.0,
    violins: float = 6.0,
    falls: int = 3,
) -> dict:
    return {
        "step": step,
        "falls": falls,
        "songs": {"a": instrumental - 1, "b": instrumental + 1},
        "instrumental": instrumental,
        "lead": 10.0,
        "URMP": urmp,
        "the 25": violins,
    }


class MarkTests(unittest.TestCase):
    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name).resolve()
        self.run_folder = self.folder / "long"
        self.run_folder.mkdir()
        guests = self.folder / "guest_bands.json"
        guests.write_text(
            json.dumps({"heavy": [], "round-22": [{"name": "u01"}]}), encoding="utf-8"
        )
        self.enterContext(mock.patch.object(train, "GUESTS", guests))

    def whole_plan(self) -> dict:
        pinned = {}
        for name, content in (
            ("listed", [{"song": song} for song in ("a01", "a02", "c07", "f05")]),
            ("noises", {}),
            ("windows", []),
            ("effects_over", []),
            ("moved_places", []),
            ("second_places", []),
            ("single_tracks", []),
            ("still_copies", {}),
        ):
            pinned[name] = (
                self.pinned(name, content)["file"]
                if name == "listed"
                else self.pinned(name, content)
            )
        return {
            **PLAN,
            **UNLIKE_THE_DEFAULT,
            **pinned,
            "kept_at": [2393],
            "means": [500],
            "begin_seed": 3,
            "strange_from": 5000,
            "heavy_from": 10_000,
        }

    def plans(self) -> list[dict]:
        whole = self.whole_plan()
        return [
            whole,
            *(
                {
                    **whole,
                    **{
                        name: self.pinned(name, value) if name in PINNED else value
                        for name, value in changes.items()
                    },
                }
                for changes in WITHOUT_THE_REST
            ),
        ]

    def pinned(self, name: str, content: object) -> dict[str, str]:
        path = self.folder / f"{name}.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return {
            "file": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def fall_at(self, step: int, plan: dict, without: tuple[str, ...] = ()) -> Plan:
        return planned(
            options().parse_args(
                [
                    str(self.folder / "fall"),
                    *fall_of(self.run_folder, step, 11, plan, list(without)),
                ]
            )
        )

    def test_every_field_of_the_plan_goes_over_or_is_the_falls_own(self) -> None:
        defaults = asdict(Plan(**PLAN))
        plans = [{**defaults, **plan} for plan in self.plans()]
        for one in fields(Plan):
            if one.name not in OF_THE_FALL and one.name not in NEVER_FALLS:
                self.assertTrue(
                    any(plan[one.name] not in (one.default, {}, []) for plan in plans),
                    f"{one.name}: a new field of Plan needs a value here that is not"
                    " its default",
                )
        for plan in plans:
            fall = asdict(self.fall_at(20_000, plan))
            self.assertEqual(
                {
                    name: value
                    for name, value in fall.items()
                    if name not in OF_THE_FALL
                },
                {
                    name: value
                    for name, value in {**plan, **NOT_OF_A_FALL, "only_at": {}}.items()
                    if name not in OF_THE_FALL
                },
            )
        self.assertEqual(
            (
                fall["steps"],
                fall["kept_every"],
                fall["warmup"],
                fall["seed"],
                fall["begin"],
            ),
            (3000, 3000, 100, 11, str(self.run_folder / "weights-0020000.pt")),
        )

    def test_bands_that_came_in_on_the_way_are_in_the_fall_if_they_were_learned(
        self,
    ) -> None:
        plan = self.whole_plan()
        self.assertEqual(
            [
                (
                    one.strange_bands,
                    one.strange_softer,
                    one.heavy_bands,
                    one.heavy_softer,
                    one.heavy_list,
                )
                for one in (self.fall_at(step, plan) for step in (5000, 10_000, 12_000))
            ],
            [
                (0.0, 0.0, 0.0, 0.0, ""),
                (0.2, 3.0, 0.0, 0.0, ""),
                (0.2, 3.0, 0.25, 8.0, "round-22"),
            ],
        )

    def test_what_a_fall_cannot_take_over_is_refused_by_name(self) -> None:
        plan = self.whole_plan()
        with self.assertRaisesRegex(SystemExit, "long was a measurement with only_at"):
            fall_of(
                self.run_folder,
                2000,
                11,
                {**plan, "only_at": {"file": "at.json", "sha256": "0"}},
                [],
            )
        with self.assertRaisesRegex(SystemExit, "a_later_idea"):
            fall_of(self.run_folder, 20_000, 11, {**plan, "a_later_idea": 1}, [])
        with (
            mock.patch.dict(marks_of.OPTIONS, {"narrow_band": "--no-such-option"}),
            self.assertRaisesRegex(SystemExit, "narrow_band$"),
        ):
            fall_of(self.run_folder, 20_000, 11, plan, [])
        pathlib.Path(plan["windows"]["file"]).write_text("[1]", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "windows$"):
            fall_of(self.run_folder, 20_000, 11, plan, [])

    def test_the_falls_are_the_run_itself_with_the_rate_it_had_there(self) -> None:
        with mock.patch.object(train, "SONGS", self.folder / "songs.json"):
            train.SONGS.write_text(
                json.dumps([{"song": song} for song in ("a01", "c07", "f05")]),
                encoding="utf-8",
            )
            run = self.run_folder
            (run / "plan.json").write_text(json.dumps(PLAN), encoding="utf-8")
            one, other = rows_for(run, 60_000, "abc", ["f05"])
        given = dict(zip(one["arguments"][::2], one["arguments"][1::2], strict=False))
        self.assertEqual((one["name"], other["name"]), ("long-60k-11", "long-60k-12"))
        self.assertAlmostEqual(float(given["--rate"]), 2.29e-4, delta=2e-6)
        self.assertEqual(
            (given["--steps"], given["--without"], json.loads(given["--shape"])),
            ("3000", "c07,f05", {"depth": 8}),
        )
        self.assertTrue(given["--begin"].endswith("long/weights-0060000.pt"))
        self.assertEqual(
            [
                at
                for at, (a, b) in enumerate(
                    zip(one["arguments"], other["arguments"], strict=False)
                )
                if a != b
            ],
            [one["arguments"].index("--seed") + 1],
        )

    def test_new_singers_that_twice_gain_too_little_stop_the_run_at_its_best(
        self,
    ) -> None:
        self.assertEqual(
            turned([mark(10, 13.0), mark(20, 13.5), mark(30, 13.6)]),
            {"stops": False, "keep": 30},
        )
        state = turned([mark(10, 13.0), mark(20, 13.5), mark(30, 13.6), mark(40, 13.7)])
        self.assertEqual((state["stops"], state["at"], state["keep"]), (True, 40, 30))
        self.assertFalse(
            turned([mark(10, 13.0), mark(20, 13.1), mark(30, 13.4), mark(40, 13.5)])[
                "stops"
            ]
        )

    def test_a_stop_because_of_new_singers_asks_for_a_third_fall_where_it_rests(
        self,
    ) -> None:
        marks = [
            mark(10, 13.0, falls=2),
            mark(20, 13.5, falls=2),
            mark(30, 13.6, falls=3),
            mark(40, 13.4, falls=2),
        ]
        self.assertEqual(
            turned(marks), {"stops": False, "at": 40, "asks": [20, 40], "keep": 30}
        )
        self.assertTrue(
            turned([marks[0], *(one | {"falls": 3} for one in marks[1:])])["stops"]
        )
        self.assertEqual(
            turned([*marks[:3], marks[3] | {"URMP": 9.6}])["why"],
            ["URMP rose by 4.6 points"],
        )

    def test_a_guard_that_rises_stops_the_run_against_the_lowest_mark_before(
        self,
    ) -> None:
        self.assertFalse(
            turned([mark(10, 13.0, 8.0), mark(20, 13.5, 4.0), mark(30, 14.0, 8.4)])[
                "stops"
            ]
        )
        state = turned([mark(10, 13.0, 8.0), mark(20, 13.5, 4.0), mark(30, 14.0, 8.6)])
        self.assertEqual((state["at"], state["keep"], len(state["why"])), (30, 20, 1))
        self.assertTrue(turned([mark(10, 13.0), mark(20, 13.5, violins=10.1)])["stops"])

    def test_only_new_singers_count_and_one_fall_gives_no_verdict(self) -> None:
        rows = [
            {
                "song": "a",
                "group": "new singer, one voice",
                "db": {"instrumental": 12.0},
            },
            {
                "song": "b",
                "group": "known singer, one voice",
                "db": {"instrumental": 20.0},
            },
        ]
        self.assertEqual(
            (new_singers(rows, "instrumental"), new_singers(rows, "lead")),
            ({"a": 12.0}, {}),
        )
        first, second = mark(10, 13.0), mark(10, 14.0)
        self.assertEqual(of_falls(10, [first, second])["instrumental"], 13.5)
        self.assertIn("no verdict", told({10: {"one": first}}))
        self.assertIn(
            "| 10 | **apart** | 1.00 |", told({10: {"one": first, "other": second}})
        )

    def test_the_middle_song_and_the_number_that_gained_stand_beside_the_mean(
        self,
    ) -> None:
        songs = {"a": 10.0, "b": 12.0, "c": 14.0}
        first, one_song = mark(10, 12.0) | {"songs": songs}, mark(20, 13.0) | {
            "songs": songs | {"a": 13.6, "b": 11.7, "c": 13.7}
        }
        said = told(
            {
                10: {"one": first, "other": first},
                20: {"one": one_song, "other": one_song},
            }
        )
        self.assertIn("| 20 over 10, the best before | +1.00 | -0.30 | 1 of 3 |", said)
        self.assertIn(
            "| 10: its highest fall over its lowest | +0.00 | +0.00 | 0 of 3 |", said
        )
