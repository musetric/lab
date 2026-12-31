from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

import torch

from musetric_toolkit.stem_training import curve_points
from musetric_toolkit.stem_training.curve_points import (
    FULL,
    LEFT_OUT,
    asked_stems,
    errand,
    noise_of,
    told_rows,
    waiting,
    where_it_goes,
)
from musetric_toolkit.stem_training.song_unet import RATE, STEMS


def row(
    song: str, group: str, seconds: float, value: float, learned: bool = False
) -> dict:
    return {
        "step": 1000,
        "song": song,
        "group": group,
        "learned": learned,
        "seconds": seconds,
        "db": {"band": value},
        "untouched": {"band": 1.0},
        "percent": {},
    }


ALIKE = 0.5
GROUPS = {"learned by the old run": ("c07",)}


class CurvePoints(unittest.TestCase):
    def test_a_song_is_asked_only_for_what_its_stems_can_tell(self) -> None:
        full = ["instrumental", "lead", "harmony", "backing", "whole voice"]
        self.assertEqual(
            asked_stems({"asked": full}),
            [
                "instrumental",
                "lead",
                "harmony",
                "backing",
                "lead+fx",
                "harmony+backing",
            ],
        )
        self.assertEqual(
            asked_stems({"asked": ["instrumental", "lead+fx"]}),
            ["instrumental", "lead+fx"],
        )

    def test_rows_keep_the_groups_apart(self) -> None:
        passages = [{"db": db, "at": [0, 4], "swapped": db > 0} for db in (0, 3, 6)]
        rows = [
            row("h10", "new singers", 100, 10.0),
            row("c07", "new singers", 300, 14.0),
            row("d07", "known singers", 100, 20.0),
            row("b05", "new singers", 100, 90.0, True),
        ]
        rows.append(
            {
                "step": 1000,
                "song": "j19",
                "group": "known singers",
                "learned": False,
                "passages": passages,
            }
        )
        told = {(one["group"], one["stem"]): one for one in self.told("long", rows)}
        new = told["new singers", "band"]
        self.assertEqual(
            (
                new["value"],
                new["by_seconds"],
                new["without_what_the_old_run_learned"],
                new["songs_without"],
            ),
            (12.0, 13.0, 10.0, 1),
        )
        self.assertEqual(told["known singers", "band"]["value"], 20.0)
        self.assertEqual(
            [
                told["known singers", f"swapped, second voice {db:+d} dB"]["value"]
                for db in (0, 3, 6)
            ],
            [0.0, 100.0, 100.0],
        )
        json.dumps(list(told.values()))

    def told(self, run: str, rows: list[dict]) -> list[dict]:
        with mock.patch.object(curve_points, "songs_for", GROUPS.__getitem__):
            return told_rows(run, rows)

    def test_the_noise_that_is_not_in_the_voices_is_in_the_band(self) -> None:
        dice, seconds = torch.Generator().manual_seed(3), 8
        stems = torch.zeros(len(STEMS), 2, seconds * RATE)
        stems[-1] = torch.randn(2, seconds * RATE, generator=dice) * 0.1
        stems[0, :, 4 * RATE :] = torch.randn(2, 4 * RATE, generator=dice) * 0.1
        hiss = (torch.randn(1, seconds * RATE, generator=dice)).numpy()

        def separate(mixture: torch.Tensor, noise: bool) -> torch.Tensor:
            found, laid = stems.clone(), mixture - stems.sum(0)
            sung = torch.arange(mixture.shape[1]) >= 4 * RATE
            found[0] += laid * torch.where(sung, 0.6, 0.1)
            found[-1] += laid * torch.where(sung, 0.4, 0.9)
            return found

        model = types.SimpleNamespace(
            separate=separate, config=types.SimpleNamespace(noise=False)
        )
        with mock.patch.object(
            curve_points, "recorded_over", lambda *_: {"steady": {"a room": hiss}}
        ):
            told = noise_of(model, stems, stems, 0, [])
        self.assertAlmostEqual(told["noise in the voices, recorded"], 1.0, delta=0.05)
        self.assertAlmostEqual(
            told["noise in the band where nobody sings, recorded"], 90.0, delta=0.5
        )
        self.assertAlmostEqual(
            told["noise in the band all along, recorded"], 65.0, delta=0.5
        )

    def test_an_effect_is_found_apart_from_a_copy_of_its_lead(self) -> None:
        dice, seconds = torch.Generator().manual_seed(4), 4
        stems = torch.zeros(len(STEMS), 2, seconds * RATE)
        stems[0], stems[-1] = (
            torch.randn(2, seconds * RATE, generator=dice) * 0.1 for _ in range(2)
        )
        wet = torch.randn(2, seconds * RATE, generator=dice) * 0.03

        def separate(mixture: torch.Tensor) -> torch.Tensor:
            laid = mixture - stems.sum(0)
            alike = (
                float((laid * stems[0]).sum()) / float(laid.norm() * stems[0].norm())
                > ALIKE
            )
            return (
                stems
                + laid
                * torch.tensor(
                    [0.95, 0.05, 0, 0, 0] if alike else [0.3, 0.45, 0, 0, 0.25]
                )[:, None, None]
            )

        told = where_it_goes(
            types.SimpleNamespace(separate=separate),
            stems[0],
            stems.sum(0),
            stems,
            wet,
            "a room",
        )
        for what, share in (
            ("effect found", 40),
            ("effect in the lead", 30),
            ("effect in the band", 25),
            ("copy of the lead taken for an effect", 5),
        ):
            self.assertAlmostEqual(told[f"{what}, a room"], share, delta=0.1)

    def test_the_first_run_goes_first(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        tmp_path = Path(held.name)
        first, second = tmp_path / "long", tmp_path / "old"
        for run, steps in ((first, (1000, 2393, 15000)), (second, (2393,))):
            run.mkdir()
            for step in steps:
                path = run / f"weights-{step:07}.pt"
                path.touch()
                os.utime(path, (0, 0))
        tried, order = defaultdict(int), []
        while found := waiting([first, second], tried):
            what, path = found
            order.append((what, path.parent.name, int(path.stem.split("-")[1])))
            kept = path.parent / ("curve.jsonl" if what == "curve" else "check.jsonl")
            with kept.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"step": order[-1][2]}) + "\n")
        self.assertEqual(
            order,
            [
                ("curve", "long", 1000),
                ("curve", "long", 2393),
                ("full", "long", 2393),
                ("curve", "old", 2393),
            ],
        )
        self.assertNotIn(LEFT_OUT[0], FULL)

    def test_an_errand_runs_once(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        folder = Path(held.name)
        self.assertIsNone(errand(folder))
        (folder / "errands.jsonl").write_text(
            "".join(
                json.dumps({"name": name, "command": ["a.py"]}) + "\n"
                for name in ("old", "app")
            ),
            encoding="utf-8",
        )
        self.assertEqual(errand(folder), ("errand", Path("old")))
        (folder / "cost.jsonl").write_text(
            json.dumps({"what": "errand", "step": "old", "ended": 1}) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(errand(folder), ("errand", Path("app")))
