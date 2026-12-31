from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from musetric_toolkit.stem_training import outlook
from musetric_toolkit.stem_training.outlook import as_drawn, shares_of, stays, told_of


def song(singer: str, band: str | None = None, voices: int | str = 1) -> dict:
    return {"singer": singer, "voices": voices} | ({"band": band} if band else {})


class StayTests(unittest.TestCase):
    def test_what_stays_is_said_from_nothing_to_six_songs(self) -> None:
        self.assertEqual(
            [stays(0, 0), stays(0, 0, 3), stays(4, 1), stays(5, 2), stays(6, 2)],
            [
                "**none**",
                "**no song**, only alone",
                "**one person**",
                "under six songs",
                "",
            ],
        )

    def test_one_song_and_another_voice_alone_are_two_people(self) -> None:
        self.assertEqual(stays(1, 1, 1), "under six songs")


class ShareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.songs = [
            *(song("often", "often") for _ in range(9)),
            song("once", "once"),
            song("alone"),
        ]
        self.voices, self.bands = shares_of(
            self.songs, [as_drawn(one) for one in self.songs]
        )

    def test_all_draws_are_shared_out_among_voices_and_among_bands(self) -> None:
        self.assertAlmostEqual(sum(self.voices.values()), 1)
        self.assertAlmostEqual(sum(self.bands.values()), 1)

    def test_a_singer_of_nine_songs_is_drawn_three_times_as_often_as_one_of_one(
        self,
    ) -> None:
        self.assertAlmostEqual(self.voices["often"] / self.voices["once"], 3)

    def test_a_voice_without_a_band_always_takes_one_of_another_song(self) -> None:
        self.assertNotIn("alone", self.bands)
        self.assertGreater(self.bands["often"], self.voices["often"])

    def test_songs_are_drawn_apart_by_how_many_voices_have_files(self) -> None:
        voices, _ = shares_of(
            kinds := [
                song("both", "x", 3),
                song("one", "x", 2),
                song("lead", "x"),
                song("heap", "x", "heap"),
            ],
            [as_drawn(one) for one in kinds],
        )
        self.assertEqual(
            {name: round(share, 2) for name, share in voices.items()},
            {"both": 0.4, "one": 0.27, "lead": 0.25, "heap": 0.08},
        )


class RowTests(unittest.TestCase):
    def test_a_song_of_the_list_or_of_a_round_without_a_row_is_missed(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        recordings = [
            {"song": "a01", "singer": "one", "voices": 1},
            {"title": "known", "round": 11},
        ]
        lists = {
            "outlook.json": {
                "rows": {},
                "out": {"left out": "it hisses"},
                "waits": {},
                "never_kept": [],
                "recordings": recordings,
            },
            "songs.json": [{"song": "a01"}, {"song": "a02"}],
            "rounds/round-11/songs.json": {
                "songs": [
                    {"title": title} for title in ("known", "left out", "forgotten")
                ]
            },
        }
        for name, rows in lists.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(json.dumps(rows), encoding="utf-8")
        for name, value in (
            ("HERE", folder),
            ("PROJECT", folder),
            ("kinds", lambda: {"songs": []}),
        ):
            self.enterContext(mock.patch.object(outlook, name, value))
        self.assertEqual(outlook.Outlook().missing(), ["a02", "round 11: forgotten"])

    def test_a_height_is_told_by_its_step_and_else_not_told(self) -> None:
        self.assertEqual(
            [told_of({"height": 200}, "height"), told_of({}, "height")],
            ["147 to 262, D3 to C4", "not told"],
        )
