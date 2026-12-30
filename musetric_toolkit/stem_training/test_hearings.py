from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from musetric_toolkit.stem_training.hearings import (
    MOST_HEARINGS,
    Card,
    Source,
    TooFewSeconds,
    examples_of_each,
    heard_most,
    in_places,
    parted,
    shuffled,
)

WINDOWS_S = 43.36


class Hearings(unittest.TestCase):

    def test_no_real_second_is_heard_more_often_than_the_limit(self):
        sources = [
            Source("piano", "a", 27.5, 196.3 / 265.2),
            Source("bass", "b", 24.0, 106.6 / 210.9),
            Source("drum", "c", 25.3, 26.2 / 198.7),
            Source("band", "d", 97.4, 0.98),
        ]
        each = examples_of_each("instruments", sources, 800, WINDOWS_S)
        self.assertEqual(sum(each.values()), 800)
        self.assertEqual((each["piano"], each["bass"]), (85, 109))
        for source in sources:
            self.assertLessEqual(
                source.heard(each[source.name], WINDOWS_S), MOST_HEARINGS
            )
        with self.assertRaisesRegex(
            TooFewSeconds,
            (
                "instruments: 900 places in the examples, and the 4 "
                "there are fill 865 of them"
            ),
        ):
            examples_of_each("instruments", sources, 900, WINDOWS_S)

    def test_below_the_limit_a_second_counts_as_much_as_any_other_and_ours_three_times(
        self,
    ):
        each = examples_of_each(
            "voices",
            [
                Source("long", "a", 300),
                Source("short", "b", 100),
                Source("ours", "c", 100, weight=3),
            ],
            70,
            WINDOWS_S,
        )
        self.assertEqual(each, {"long": 30, "short": 10, "ours": 30})

    def test_nobody_sings_in_more_than_their_share(self):
        sources = [
            Source(f"{person} {song}", person, 500)
            for person in "abcdefghijklmno"
            for song in range(4 if person == "a" else 1)
        ]
        each = examples_of_each("voices", sources, 100, WINDOWS_S, most_of_person=0.1)
        self.assertEqual(
            (
                sum(each.values()),
                sum((count for name, count in each.items() if name.startswith("a "))),
            ),
            (100, 10),
        )
        self.assertLessEqual(
            max((count for name, count in each.items() if name.startswith("a "))), 3
        )

    def test_a_voice_with_a_limit_of_its_own_gives_the_rest_to_the_others(self):
        sources = [
            Source("hazy", "a", 400, most=0.06),
            Source("clean", "b", 100),
            Source("clear", "c", 100),
        ]
        self.assertEqual(
            examples_of_each("voices", sources, 100, WINDOWS_S),
            {"hazy": 6, "clean": 47, "clear": 47},
        )

    def test_what_is_laid_together_is_never_the_same_twice(self):
        draw = np.random.default_rng(1)
        names = shuffled({"a": 40, "b": 30, "c": 20, "d": 10}, draw)
        before, laid = (Counter(names), in_places(names, [2] * 30 + [1] * 40, draw))
        self.assertEqual([len(names) for names in laid], [2] * 30 + [1] * 40)
        self.assertTrue(all(len(set(names)) == len(names) for names in laid))
        self.assertEqual(Counter(name for names in laid for name in names), before)
        with self.assertRaises(TooFewSeconds):
            in_places(["a"] * 4, [2, 2], draw)

    def test_kinds_get_their_whole_shares(self):
        self.assertEqual(
            parted({"voice": 0.5, "solo": 0.3, "band": 0.2}, 7),
            {"voice": 4, "solo": 2, "band": 1},
        )

    def test_the_count_afterwards_reads_the_cards_themselves(self):
        cards = [
            Card("mix", (("voice", ("x",)), ("solo", ("y",))), ("hiss", "hum")),
            Card("solo", (("solo", ("y",)),), ()),
        ]
        self.assertEqual(
            heard_most(
                cards, [Source("y", "a", 10.0, 0.5), Source("hum", "b", 5.0)], 40.0
            ),
            [(8.0, "hum", 1), (4.0, "y", 2)],
        )


if __name__ == "__main__":
    unittest.main()
