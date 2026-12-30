from __future__ import annotations

import json
import unittest
from collections import Counter

import numpy as np

from musetric_toolkit.stem_training.diagnostics.validation import (
    counts_of,
    drawn,
    missing_somewhere,
)
from musetric_toolkit.stem_training.spread import one_sided, traits_of

HARMONY_SHARE = 0.4


def made_songs() -> list[dict]:
    draw, songs = (np.random.default_rng(0), [])
    for singer, count in enumerate((10, 6, 3, 2, *[1] * 24)):
        for _ in range(count):
            stems = {
                "dry_lead": {"sounds": float(draw.uniform(40, 200))},
                "instrumental": {},
            }
            if draw.random() < HARMONY_SHARE:
                stems["double_harmony"] = {"sounds": 30.0}
            songs.append(
                {"song": f"s{len(songs)}", "singer": f"singer {singer}", "stems": stems}
            )
    return songs


class DrawTest(unittest.TestCase):

    def setUp(self) -> None:
        self.songs = made_songs()
        self.singer = {song["song"]: song["singer"] for song in self.songs}
        self.parts = drawn(self.songs, 10, 3, 1, tries=300)

    def test_every_song_is_in_three_of_ten(self) -> None:
        self.assertEqual(
            set(Counter(name for part in self.parts for name in part).values()), {3}
        )
        self.assertEqual(
            {name for part in self.parts for name in part}, set(self.singer)
        )

    def test_an_instrument_of_several_singers_is_heard_on_both_sides(self) -> None:
        alone = [song["song"] for song in self.songs[21:]]
        traits = {
            "style": {},
            "instrument": {
                alone[at]: {kind}
                for at, kind in enumerate(
                    (
                        "sax",
                        "sax",
                        "flute",
                        "flute",
                        "flute",
                        "jinghu",
                        "jinghu",
                        "harp",
                    )
                )
            },
        }
        plain = [
            missing_somewhere(drawn(self.songs, 2, 1, seed, tries=300), traits)
            for seed in range(6)
        ]
        chosen = [
            missing_somewhere(
                drawn(self.songs, 2, 1, seed, tries=300, traits=traits), traits
            )
            for seed in range(6)
        ]
        self.assertTrue(any(plain))
        self.assertLess(sum(map(len, chosen)), sum(map(len, plain)))
        self.assertNotIn("harp", [entry for row in chosen for entry in row])
        self.assertEqual(drawn(self.songs, 10, 3, 1, tries=300), self.parts)

    def test_no_singer_stands_on_both_sides(self) -> None:
        for part in self.parts:
            inside = {self.singer[name] for name in part}
            self.assertFalse(
                inside & {self.singer[name] for name in self.singer if name not in part}
            )

    def test_ambiguous_singer_or_song_and_empty_training_split_are_refused(
        self,
    ) -> None:
        for rows in (
            [self.songs[0], self.songs[0]],
            [{**self.songs[0], "singer": ""}],
        ):
            with self.assertRaises(ValueError):
                drawn(rows, 2, 1, 0)
        with self.assertRaises(ValueError):
            drawn(self.songs, 2, 2, 0)

    def test_the_parts_are_nearly_as_large(self) -> None:
        by_name = {song["song"]: song for song in self.songs}
        sizes = np.array(
            [sum(counts_of(by_name[name]) for name in part) for part in self.parts]
        )
        self.assertLess(sizes[:, 0].std() / sizes[:, 0].mean(), 0.15)
        self.assertLess(sizes[:, 1].std() / sizes[:, 1].mean(), 0.15)

    def test_the_same_seed_draws_the_same(self) -> None:
        self.assertEqual(
            json.dumps(self.parts), json.dumps(drawn(self.songs, 10, 3, 1, tries=300))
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
