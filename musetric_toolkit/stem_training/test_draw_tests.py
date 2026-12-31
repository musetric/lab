from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from musetric_toolkit.stem_training import draw_tests, outlook
from musetric_toolkit.stem_training.draw_tests import (
    NOTHING_KEPT,
    RARE_BY,
    SONG_KINDS,
    Tests,
    draw,
    lent_with,
    name_of,
    person_of,
    place,
    wanted,
)

SAX, SUNG, FADO = ("instrument", "saxophone"), ("manner", "sung"), ("style", "fado")


def drawn(
    kinds: list[set],
    singers: list[str] | None = None,
    kept: tuple = (),
    new: list[bool] | None = None,
    names: list[str] | None = None,
) -> list[int]:
    singers = singers or [f"singer {at}" for at in range(len(kinds))]
    return draw(
        [{"singer": singer} for singer in singers],
        kinds,
        list(kept),
        new or [True] * len(kinds),
        names or [f"song {at}" for at in range(len(kinds))],
        SONG_KINDS,
        RARE_BY,
    )[0]


class CountTests(unittest.TestCase):
    def test_a_kind_gives_one_in_six_of_its_new_songs_and_at_least_one(self) -> None:
        self.assertEqual(
            [
                wanted(5, 5),
                wanted(6, 6),
                wanted(11, 11),
                wanted(12, 12),
                wanted(9, 5),
                wanted(96, 46),
            ],
            [0, 1, 1, 2, 1, 7],
        )


class DrawTests(unittest.TestCase):
    def test_the_first_by_the_hash_of_the_name_is_kept_in_whatever_order_they_stand(
        self,
    ) -> None:
        names = [f"song {at}" for at in range(6)]
        first = min(names, key=place)
        for order in (names, names[::-1]):
            self.assertEqual(
                [order[at] for at in drawn([{SAX}] * 6, names=order)], [first]
            )

    def test_never_two_of_one_singer(self) -> None:
        self.assertEqual(len(drawn([{SAX}] * 12, singers=["one"] * 12)), 1)

    def test_a_song_kept_before_counts_and_so_does_its_singer(self) -> None:
        self.assertEqual(drawn([{SAX}] * 6, kept=(3,)), [3])
        self.assertEqual(
            drawn([{SAX}] * 6 + [{SUNG}] * 6, singers=["one"] * 12, kept=(3,)), [3]
        )

    def test_a_song_with_a_kind_of_under_six_is_learned_from(self) -> None:
        self.assertEqual(drawn([{SAX, FADO}] * 5 + [{SAX}]), [5])

    def test_nothing_is_kept_of_the_kinds_that_are_named(self) -> None:
        for kind in NOTHING_KEPT:
            self.assertEqual(drawn([{SUNG, ("instrument", kind)}] * 12), [])

    def test_what_older_weights_have_learned_is_not_drawn(self) -> None:
        self.assertEqual(drawn([{SAX}] * 7, new=[False] * 6 + [True]), [6])

    def test_one_song_serves_every_kind_it_holds(self) -> None:
        self.assertEqual(len(drawn([{SAX, SUNG}] * 6)), 1)


def song(title: str, singer: str, **told) -> dict:
    return {
        "title": title,
        "singer": singer,
        "band": f"band of {title}",
        "round": 11,
        "voices": 1,
        "instruments": ["saxophone"],
        "manner": "sung",
        "style": "rock",
        "language": "English",
        **told,
    }


def alone(number: int, who: str, **told) -> dict:
    return {
        "round": 17,
        "single": f"v{number:02}",
        "singer": who,
        "manner": "screamed",
        "height": 200,
        **told,
    }


def small_outlook(**changed) -> dict:
    recordings = [
        *(
            {**song(f"song {at}", f"singer {at}"), "song": f"a{at:02}"}
            for at in range(3)
        ),
        song("kept before", "singer kept", only="testing"),
        *(song(f"coming {at}", f"singer {10 + at}") for at in range(12)),
        song("left out", "singer out"),
        song("of the lent band", "Ann Lee"),
        alone(1, "voice kept", only="testing"),
        *(alone(at, f"voice {at}") for at in range(2, 14)),
        alone(14, "voice that waits", waits="a word"),
    ]
    told = {
        "rows": {
            "style": ["rock"],
            "instrument": ["saxophone"],
            "manner": ["sung", "screamed"],
        },
        "out": {"left out": "it hisses"},
        "waits": {"a word": "nobody has answered"},
        "never_kept": ["coming 0"],
        "recordings": recordings,
    }
    told["recordings"] = [one for one in recordings if name_of(one) not in told["out"]]
    return told | changed


class ListTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        told = small_outlook()
        lists = {
            "outlook": told,
            "songs": [
                {"song": f"a{at:02}", "stems": {"dry_lead": {}, "instrumental": {}}}
                for at in range(3)
            ],
            "guest_bands": {
                "lent": [{"name": "u01", "heard": {"voices": [], "band": ["Ann Lee"]}}]
            },
        }
        for name, rows in lists.items():
            (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        bands = {
            "songs": [
                {"song": f"a{at:02}", "band": {"saxophone": []}} for at in range(3)
            ]
        }
        for module, name, value in (
            (outlook, "HERE", folder),
            (outlook, "kinds", lambda: bands),
            (draw_tests, "GUESTS", folder / "guest_bands.json"),
        ):
            self.enterContext(mock.patch.object(module, name, value))
        self.outlook = outlook.Outlook()
        self.songs = [name_of(one) for one in self.outlook.coming]
        self.alone = [name_of(one) for one in self.outlook.single]

    def test_what_was_kept_before_stays_and_a_kind_gives_its_share(self) -> None:
        kept = Tests(self.outlook, self.songs, self.alone).names()
        self.assertEqual(
            (kept["songs"][0], kept["alone"][0]), ("kept before", "17 v01")
        )
        self.assertEqual((len(kept["songs"]), len(kept["alone"])), (2, 2))
        self.assertLessEqual({*kept["songs"][1:]}, {*self.songs})

    def test_nobody_is_kept_twice(self) -> None:
        tests = Tests(self.outlook, self.songs, self.alone)
        for several, indices in (
            (tests.songs, tests.kept_songs),
            (tests.alone, tests.kept_alone),
        ):
            people = [person_of(several[index]) for index in indices]
            self.assertEqual(len(people), len(set(people)))

    def test_what_stays_out_is_neither_drawn_nor_counted_whatever_is_answered(
        self,
    ) -> None:
        with_it, without = (
            Tests(self.outlook, names, [])
            for names in ([*self.songs, "left out"], self.songs)
        )
        self.assertEqual(
            (with_it.names(), with_it.song_counts, with_it.out),
            (without.names(), without.song_counts, ["left out"]),
        )

    def test_who_plays_in_a_lent_band_is_learned_from_and_never_a_test(self) -> None:
        tests = Tests(self.outlook, self.songs, self.alone)
        self.assertEqual([*tests.lent], ["of the lent band"])
        self.assertIn("of the lent band", tests.names()["to_learn"])

    def test_a_player_of_a_lent_band_is_found_beside_others_and_as_the_maker_of_a_band(
        self,
    ) -> None:
        players = {"Ann Lee": "u01"}
        self.assertEqual(
            lent_with({"player": "Bo Ek and ann lee"}, players),
            ["Ann Lee plays in u01"],
        )
        self.assertEqual(
            lent_with({"singer": "Bo Ek", "band": "Ann Lee"}, players),
            ["Ann Lee plays in u01"],
        )
        self.assertEqual(lent_with({"singer": "Bo Ek"}, players), [])

    def test_what_waits_for_a_word_is_never_learned_from(self) -> None:
        names = Tests(self.outlook, self.songs, self.alone).names()
        self.assertEqual(names["waiting"], ["17 v14"])
        self.assertNotIn("17 v14", names["to_learn"])

    def test_songs_that_are_labelled_first_are_all_learned_from(self) -> None:
        self.assertIn(
            "coming 0", Tests(self.outlook, self.songs, []).names()["to_learn"]
        )

    def test_a_name_that_nobody_knows_stops_it(self) -> None:
        with self.assertRaises(SystemExit):
            Tests(self.outlook, ["no such song"], [])
