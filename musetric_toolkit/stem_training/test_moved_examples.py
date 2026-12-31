from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training import test_laid
from musetric_toolkit.stem_training.examples import Examples

BAND = test_laid.BAND


class MovedExamplesTest(unittest.TestCase):
    tearDownClass = classmethod(test_laid.LaidTests.tearDownClass.__func__)
    pinned = classmethod(test_laid.LaidTests.pinned.__func__)

    @classmethod
    def setUpClass(cls) -> None:
        test_laid.LaidTests.setUpClass.__func__(cls)
        cls.moved = {
            "solos": [
                {
                    "name": f"solo-{name}",
                    "player": name,
                    "song": name,
                    "ways": {
                        "still": [cls.pinned(f"{name}-still", 40 + i)],
                        "moving": [
                            cls.pinned(f"{name}-moving-{number}", 50 + 10 * i + number)
                            for number in range(3)
                        ],
                    },
                }
                for i, name in enumerate(("one", "other"))
            ],
            "voices": {
                song["song"]: {
                    "dry_lead": {
                        "of": song["stems"]["dry_lead"]["sha256"],
                        "ways": {"still": cls.pinned(f"{song['song']}-voice", 70 + i)},
                    }
                }
                for i, song in enumerate(cls.songs)
            },
            "bands": {
                "one": {
                    "of": cls.songs[0]["stems"]["instrumental"]["sha256"],
                    "ways": {
                        way: cls.pinned(f"one-band-{way}", 80 + i)
                        for i, way in enumerate(("still", "moving"))
                    },
                }
            },
        }

    def drawn(self, count: int, moved: dict | None, **changed) -> list:
        examples = Examples(
            self.songs,
            self.root,
            replace(test_laid.CALM, **changed),
            torch.device("cpu"),
            solos=None if moved else self.files,
            moved=moved,
        )
        return [examples.draw(np.random.default_rng(seed)) for seed in range(count)]

    def test_nothing_changes_while_the_chance_is_none(self) -> None:
        for before, after in zip(
            self.drawn(4, None), self.drawn(4, self.moved), strict=False
        ):
            self.assertTrue(torch.equal(before.stems, after.stems))

    def test_a_band_that_moves_is_band_and_the_voices_stay(self) -> None:
        plain, moved = self.drawn(24, None), self.drawn(24, self.moved, moved_band=0.5)
        ways = Counter()
        for before, after in zip(plain, moved, strict=False):
            self.assertTrue(torch.equal(before.stems[:BAND], after.stems[:BAND]))
            ways[after.notes.get("moved_band"), after.song] += 1
            self.assertEqual(
                "moved_band" in after.notes,
                not torch.equal(before.stems[BAND], after.stems[BAND]),
            )
        self.assertFalse({song for way, song in ways if way} - {"one"})
        self.assertEqual(
            {way for way, song in ways if song == "one"}, {None, "still", "moving"}
        )

    def test_the_ways_of_a_band_are_drawn_by_their_weights(self) -> None:
        only = Counter(
            example.notes.get("moved_band")
            for example in self.drawn(
                24,
                self.moved,
                moved_band=1.0,
                band_ways={"still": 0.0, "moving": 1.0, "wandering": 2.0},
            )
            if example.song == "one"
        )
        self.assertEqual(set(only), {"moving"})
        mostly = Counter(
            example.notes.get("moved_band")
            for example in self.drawn(
                60,
                self.moved,
                moved_band=1.0,
                band_ways={"still": 1.0, "moving": 4.0, "wandering": 0.0},
            )
            if example.song == "one"
        )
        self.assertGreater(mostly["moving"], mostly["still"] + 5)

    def test_a_drawn_band_moves_as_its_own_song_does(self) -> None:
        for example in self.drawn(24, self.moved, moved_band=1.0, other_band=1.0):
            self.assertEqual(
                "moved_band" in example.notes, example.notes["band"] == "one"
            )

    def test_a_guest_takes_the_place_of_half_of_the_strange_bands_and_of_nothing_else(
        self,
    ) -> None:
        guests = [
            {
                "name": f"guest-{number}",
                **self.pinned(f"guest-{number}", 95 + number),
                "from": 0.5,
                "to": 1.5,
            }
            for number in range(2)
        ]
        recipe = replace(test_laid.CALM, other_band=0.5, guests="round-22")
        without, with_guests = (
            Examples(
                self.songs,
                self.root,
                replace(recipe, guests=name),
                torch.device("cpu"),
                guests=guests,
            )
            for name in ("", "round-22")
        )
        self.assertEqual({wave.shape[1] for _, wave in with_guests.guests}, {44100})
        bands = Counter()
        for seed in range(80):
            before, after = (
                examples.draw(np.random.default_rng(seed))
                for examples in (without, with_guests)
            )
            bands[after.notes.get("band", "own")] += 1
            self.assertTrue(torch.equal(before.stems[:BAND], after.stems[:BAND]))
            self.assertEqual(
                after.notes.get("band", "").startswith("guest"),
                not torch.equal(before.stems[BAND], after.stems[BAND]),
            )
            self.assertEqual("band" in before.notes, "band" in after.notes)
        came = bands["guest-0"] + bands["guest-1"]
        self.assertGreater(min(bands["guest-0"], bands["guest-1"]), 3)
        self.assertLess(abs(came - (80 - bands["own"]) / 2), 10)

    def test_half_of_what_is_laid_moves_and_all_solos_went_through_the_code(
        self,
    ) -> None:
        told = Counter(
            example.notes["laid"]["of"].split(" ")[-1]
            for example in self.drawn(40, self.moved, laid=1.0, laid_voice=0.0)
        )
        self.assertEqual(set(told), {"still", "moving"})
        self.assertGreater(min(told.values()), 10)
        voices = Counter(
            example.notes["laid"]["of"].endswith("still")
            for example in self.drawn(40, self.moved, laid=1.0, laid_voice=1.0)
            if "dry_lead" in example.notes["laid"]["of"]
        )
        self.assertGreater(min(voices[True], voices[False]), 4)

    def test_a_copy_of_another_file_is_refused(self) -> None:
        wrong = {
            **self.moved,
            "bands": {"one": {**self.moved["bands"]["one"], "of": "another"}},
        }
        with self.assertRaises(ValueError):
            self.drawn(1, wrong, moved_band=0.5)
