from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from musetric_toolkit.stem_training.diagnostics import withheld
from musetric_toolkit.stem_training.spread import (
    counted,
    one_sided,
    songs_named,
    told,
    traits_of,
)


def made(
    voices: dict[str, str], bands: dict[str, str]
) -> dict[str, dict[str, set[str]]]:
    songs = [
        {
            "song": song,
            "singer": "page",
            "heard": {"voices": [singer] if singer else [], "band": [bands[song]]},
        }
        for song, singer in voices.items()
    ]
    return traits_of(
        songs,
        {"recordings": [{"song": song, "style": "rock"} for song in voices]},
        {"songs": [{"song": song, "band": {"flute": []}} for song in voices]},
    )


class SpreadTest(unittest.TestCase):
    def setUp(self) -> None:
        names = [f"s{at}" for at in range(8)]
        self.parts = {"one": names[:4], "other": names[4:]}
        self.traits = made(
            {name: f"singer {name}" for name in names} | {"s7": ""},
            {name: "Tom" if name in ("s0", "s1", "s2") else "Ann" for name in names},
        )

    def test_a_player_with_all_songs_in_one_part_is_named(self) -> None:
        self.assertEqual(
            one_sided(self.parts, self.traits), [("player", "Tom", [3, 0])]
        )
        self.assertIn(
            "ONE SIDE ONLY, player Tom: 3 of 4 in one, 0 of 4 in other",
            told(self.parts, self.traits),
        )

    def test_a_player_on_both_sides_is_counted_and_not_named(self) -> None:
        self.assertEqual(
            counted(self.parts, self.traits["player"]), {"Ann": [1, 4], "Tom": [3, 0]}
        )
        even = {"one": ["s0", "s3", "s4"], "other": ["s1", "s2", "s5"]}
        self.assertEqual(one_sided(even, self.traits, 2), [])
        self.assertIn("stands on one side only", told(even, self.traits, 2))

    def test_the_page_names_the_singer_where_nobody_is_heard_by_name(self) -> None:
        self.assertEqual(self.traits["singer"]["s7"], {"page"})

    def test_a_song_that_is_not_known_is_told(self) -> None:
        self.assertIn(
            "not in the list of today: f05",
            told({**self.parts, "old": ["f05"]}, self.traits),
        )

    def test_a_run_is_read_by_its_plan(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            listed, plan = Path(folder) / "songs.json", Path(folder) / "plan.json"
            listed.write_text(
                json.dumps([{"song": "a"}, {"song": "b"}, {"song": "c"}]),
                encoding="utf-8",
            )
            plan.write_text(
                json.dumps({"songs": [], "without": ["b"], "listed": str(listed)}),
                encoding="utf-8",
            )
            self.assertEqual(songs_named(plan), ["a", "c"])
            plan.write_text(
                json.dumps({"songs": ["c", "b"], "without": ["b"]}), encoding="utf-8"
            )
            self.assertEqual(songs_named(plan), ["c"])

    def test_a_run_without_a_list_of_its_own_has_that_of_its_commit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            run, then = (
                Path(folder) / "run",
                Path(folder) / "code" / "abc" / "tools" / "train",
            )
            run.mkdir(), then.mkdir(parents=True)
            (then / "songs.json").write_text(
                json.dumps([{"song": "old"}, {"song": "out"}]), encoding="utf-8"
            )
            (run / "starts.jsonl").write_text(
                json.dumps({"code": "abc"}) + "\n", encoding="utf-8"
            )
            (run / "plan.json").write_text(
                json.dumps({"songs": [], "without": ["out"]}), encoding="utf-8"
            )
            self.assertEqual(songs_named(run / "plan.json"), ["old"])

    def test_who_draws_parts_is_told_how_they_are_spread(self) -> None:
        songs = [
            {
                "song": f"s{at}",
                "singer": f"singer {at // 3}",
                "stems": {"dry_lead": {"sounds": 60}},
            }
            for at in range(12)
        ]
        traits = traits_of(
            [
                {**song, "heard": {"voices": [song["singer"]], "band": []}}
                for song in songs
            ],
            {"recordings": []},
            {"songs": []},
        )
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "all.json").write_text(json.dumps(songs), encoding="utf-8")
        with (
            contextlib.redirect_stdout(io.StringIO()) as said,
            mock.patch.object(withheld, "known_traits", lambda: traits),
        ):
            withheld.main(
                [
                    str(folder),
                    "--list",
                    str(folder / "all.json"),
                    "--parts",
                    "2",
                    "--of-each",
                    "1",
                ]
            )
        parts = json.loads((folder / "parts-2-1.json").read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(parts[0] + parts[1]), sorted(song["song"] for song in songs)
        )
        self.assertIn(told({"1": parts[0], "2": parts[1]}, traits), said.getvalue())
        self.assertRegex(said.getvalue(), "ONE SIDE ONLY, singer singer 0: (3 of|0 of)")
