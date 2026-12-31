from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_training.diagnostics import withheld
from musetric_toolkit.stem_training.diagnostics.test_validation import made_songs
from musetric_toolkit.stem_training.diagnostics.validation import counts_of
from musetric_toolkit.stem_training.diagnostics.withheld import twin, with_laid
from musetric_toolkit.stem_training.song_unet import RATE

HEARD = 1e-3


class TwinTest(unittest.TestCase):
    def test_a_twin_is_as_large_and_shares_no_song(self) -> None:
        songs = made_songs()
        left = [song["song"] for song in songs[:10]]
        by_chance = twin(songs, [left], 1, tries=2000)
        self.assertEqual(len(set(by_chance)), len(left))
        self.assertFalse(set(by_chance) & set(left))
        kind, chance = (
            sum(counts_of(song) for song in songs if song["song"] in names)
            for names in (left, by_chance)
        )
        self.assertLess(abs(kind[1] - chance[1]), 0.1 * kind[1])
        self.assertLessEqual(abs(kind[2] - chance[2]), 1)
        self.assertNotEqual(by_chance, twin(songs, [left], 2, tries=2000))


class LaidTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        draw, long = np.random.default_rng(1), 60 * RATE
        self.songs = []
        for name in ("one", "other"):
            lead = draw.standard_normal(long) * 0.1
            lead[10 * RATE : 50 * RATE] = 0
            stems = {
                "dry_lead": lead,
                "instrumental": draw.standard_normal(long) * 0.05,
            }
            self.songs.append(
                {
                    "song": name,
                    "singer": name,
                    "stems": {
                        stem: self.pinned(f"{name}-{stem}.flac", wave)
                        for stem, wave in stems.items()
                    },
                }
            )

    def pinned(self, name: str, wave: np.ndarray) -> dict:
        path = self.root / name
        sf.write(path, np.stack([wave, wave], 1), RATE, subtype="PCM_16")
        return {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_a_laid_voice_stands_in_the_band_where_the_list_says_and_nowhere_else(
        self,
    ) -> None:
        listed = {song["song"]: song for song in self.songs}
        self.enterContext(
            mock.patch.object(withheld, "singers_to_lay", lambda: ["one", "other"])
        )
        songs, plants = with_laid(
            self.songs, 1, 3, self.root / "laid", listed, self.root
        )
        (changed,) = {plant["song"] for plant in plants}
        self.assertTrue(all(plant["voice_of"] != changed for plant in plants))
        before, after = (
            sf.read(
                self.root
                / {song["song"]: song for song in some}[changed]["stems"][
                    "instrumental"
                ]["file"],
                always_2d=True,
            )[0]
            for some in (self.songs, songs)
        )
        moved = np.abs(after - before).max(1) > HEARD
        there = np.zeros(len(moved), dtype=bool)
        for plant in plants:
            there[int(plant["from"] * RATE) : int(plant["to"] * RATE)] = True
        self.assertFalse(moved[~there].any())
        self.assertGreater(moved[there].mean(), 0.5)
        untouched = next(song for song in songs if song["song"] != changed)
        self.assertEqual(untouched, listed[untouched["song"]])
