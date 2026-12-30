from __future__ import annotations

import json
import unittest

from musetric_toolkit.stem_training.next_songs import changed, with_a_find, with_noise


class NextSongsTests(unittest.TestCase):

    def setUp(self) -> None:
        self.song = {
            "song": "a",
            "dry": True,
            "stems": {
                "dry_lead": {"file": "lead"},
                "backing": {"file": "backing"},
                "instrumental": {"file": "band"},
            },
        }

    def test_every_change_does_one_thing_and_leaves_the_song_it_was_given(self) -> None:
        before = json.dumps(self.song)
        wet = changed(self.song, {"wet": True})
        self.assertEqual((wet["wet"], "dry" in wet), (True, False))
        self.assertEqual(
            changed(
                {**self.song, "skip": [["1:00", "1:10"]]}, {"cut": [["0:05", "0:07.5"]]}
            )["skip"],
            [["0:05", "0:07.5"], ["1:00", "1:10"]],
        )
        self.assertEqual(
            set(changed(self.song, {"leave_out": "backing"})["stems"]),
            {"dry_lead", "instrumental"},
        )
        self.assertEqual(
            changed(self.song, {"stems": "new", "sha256": {"backing": "x"}})["stems"],
            {"backing": {"file": "new/backing.flac", "sha256": "x"}},
        )
        moved = changed(
            self.song,
            {"move": "backing", "to": "instrumental", "places": [["1:02.5", "1:04"]]},
        )
        self.assertEqual(moved["away"], {"backing": {"instrumental": [[62.5, 64.0]]}})
        noisy = with_noise(
            moved,
            {
                "backing": {"file": "noise", "sha256": "y"},
                "double_harmony": {"file": "none", "sha256": "z"},
            },
        )
        self.assertEqual(
            noisy["away"],
            {
                "backing": {
                    "instrumental": [[62.5, 64.0], {"file": "noise", "sha256": "y"}]
                }
            },
        )
        self.assertEqual(json.dumps(self.song), before)
        self.assertRaises(
            SystemExit,
            changed,
            self.song,
            {"move": "voices", "to": "instrumental", "places": []},
        )

    def test_noise_leaves_only_tracks_with_a_steady_find(self) -> None:
        finds = [
            {"song": "a", "track": "dry_lead", "kind": "floor"},
            {"song": "a", "track": "backing", "kind": "click"},
            {"song": "b", "track": "backing", "kind": "pop"},
        ]
        self.assertEqual(
            with_a_find(
                {"a": {"dry_lead": 1, "backing": 2}, "b": {"backing": 3}}, finds
            ),
            {"a": {"dry_lead": 1}},
        )

    def test_a_new_song_comes_whole_and_only_once(self) -> None:
        row = {
            "song": "z",
            "new": {"singer": "one", "stems": {"voices": {"file": "v"}}},
            "why": "he heard it",
        }
        made = changed(None, row)
        self.assertEqual(
            made, {"song": "z", "singer": "one", "stems": {"voices": {"file": "v"}}}
        )
        self.assertRaises(SystemExit, changed, made, row)


if __name__ == "__main__":
    unittest.main()
