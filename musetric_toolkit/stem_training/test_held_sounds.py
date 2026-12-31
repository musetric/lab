from __future__ import annotations

import unittest
from unittest import mock

import torch

from musetric_toolkit.stem_training import held_sounds
from musetric_toolkit.stem_training.held_sounds import (
    IN_A_ROOM,
    by_maker,
    less,
    share_heard,
    told,
)
from musetric_toolkit.stem_training.solo_probe import UNTOUCHED
from musetric_toolkit.stem_training.song_unet import RATE

BANDS = ("b1", "b2", "b3", "b4")
ITEMS = [
    {"name": "one", "kind": "organ", "by": "A"},
    {"name": "two", "kind": "organ", "by": "A"},
    {"name": "three", "kind": "pad", "by": "B"},
    {"name": "choir", "kind": "sampled choir", "by": "C"},
]


def rows_with(**shares: float) -> list[dict]:
    return [
        {
            "part": "held",
            "name": name,
            "band": band,
            "way": way,
            "heard": share,
            "second": share / 2,
        }
        for name, share in shares.items()
        for band in BANDS
        for way in (UNTOUCHED, IN_A_ROOM)
    ]


class HeldSoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.object(held_sounds, "bands", lambda: BANDS))

    def test_a_maker_with_two_files_counts_once(self) -> None:
        self.assertEqual(
            by_maker(rows_with(one=0.2, two=0.4, three=0.1), ITEMS, UNTOUCHED, "heard"),
            {("organ", "A"): (0.2 + 0.4) / 2, ("pad", "B"): 0.1},
        )

    def test_a_file_that_is_not_measured_over_every_band_is_left_out(self) -> None:
        self.assertEqual(
            by_maker(rows_with(one=0.2)[2:], ITEMS, UNTOUCHED, "heard"), {}
        )

    def test_the_choirs_are_told_and_do_not_count(self) -> None:
        old, new = rows_with(one=0.1, two=0.1, three=0.1, choir=0.0), rows_with(
            one=0.2, two=0.2, three=0.1, choir=1.0
        )
        self.assertIn("+5.0 ± 5.0", less([old], [new], ITEMS))
        self.assertIn(
            "| sampled choir | 1 | as it is | as any voice | 0% | 100% |",
            told({"old": old, "new": new}, ITEMS),
        )
        self.assertIn(
            "| all but the choirs | 2 | as it is | as any voice | 10% | 15% |",
            told({"old": old, "new": new}, ITEMS),
        )

    def test_a_half_second_counts_when_a_tenth_of_its_power_is_new_in_the_voices(
        self,
    ) -> None:
        before, found = torch.zeros(5, 2, 2 * RATE), torch.zeros(5, 2, 2 * RATE)
        found[2, :, : RATE // 2] = 0.4
        found[0, :, RATE : 2 * RATE] = 0.2
        asked, loud = torch.ones(4), torch.tensor([True, True, True, True])
        self.assertEqual(
            (
                share_heard(found, before, asked, loud, [0, 2, 3]),
                share_heard(found, before, asked, loud, [2, 3]),
            ),
            (0.25, 0.25),
        )
        self.assertEqual(share_heard(2 * found, before, asked, loud, [0, 2, 3]), 0.75)
