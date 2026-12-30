from __future__ import annotations

import hashlib
import pathlib
import tempfile
import unittest
from collections import Counter
from dataclasses import replace

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.examples import Examples, Recipe, in_phrases
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.stem_loss import DEMANDS

SECONDS = 20
CALM = Recipe(
    varispeed=0.0,
    tone_db=0.0,
    effect=0.0,
    leave_out=0.0,
    alone=0.0,
    other_band=0.0,
    voices_db=0.0,
    other_voices_db=(0.0, 0.0),
)
BAND = STEMS.index("instrumental")


class LaidTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.folder.name)
        cls.songs = [
            {
                "song": name,
                "singer": name,
                "dry": True,
                "stems": {
                    stem: {**cls.pinned(f"{name}-{stem}", 100 * i + j), "sounds": 60.0}
                    for j, stem in enumerate(
                        ("dry_lead", "double_harmony", "instrumental")
                    )
                },
            }
            for i, name in enumerate(("one", "two"))
        ]
        cls.files = [
            {
                "name": f"solo-{name}",
                "player": name,
                "song": name,
                **cls.pinned(f"solo-{name}", 900 + i),
            }
            for i, name in enumerate(("one", "other"))
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    @classmethod
    def pinned(cls, name: str, seed: int) -> dict:
        path = cls.root / f"{name}.flac"
        sf.write(
            path,
            np.random.default_rng(seed).uniform(-0.1, 0.1, (SECONDS * RATE, 2)),
            RATE,
        )
        return {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def examples(self, solos: list[dict] | None = None, **changed) -> Examples:
        return Examples(
            self.songs,
            self.root,
            replace(CALM, **changed),
            torch.device("cpu"),
            solos=self.files if solos is None else solos,
        )

    def drawn(self, examples: Examples, seed: int):
        return examples.draw(np.random.default_rng(seed))

    def test_nothing_changes_while_nothing_is_laid(self) -> None:
        with_files, without = (self.examples(), self.examples(solos=[]))
        for seed in range(4):
            self.assertTrue(
                torch.equal(
                    self.drawn(with_files, seed).stems, self.drawn(without, seed).stems
                )
            )

    def test_a_laid_solo_is_band_and_the_voices_stay(self) -> None:
        plain, laid = (
            self.examples(),
            self.examples(laid=1.0, laid_voice=0.0, laid_beside=1.0),
        )
        for seed in range(4):
            before, after = (self.drawn(plain, seed), self.drawn(laid, seed))
            self.assertTrue(
                torch.allclose(before.stems[:BAND], after.stems[:BAND], atol=1e-06)
            )
            self.assertGreater(
                float((after.stems[BAND] - before.stems[BAND]).square().mean()), 1e-06
            )
            self.assertTrue(torch.equal(before.weights, after.weights))
            self.assertNotEqual(after.notes["laid"]["of"], f"solo-{after.song}")

    def test_a_laid_voice_is_asked_for_nothing_but_voice_against_band(self) -> None:
        plain, laid = (self.examples(), self.examples(laid=1.0, laid_voice=1.0))
        asked = torch.tensor([float(name == "instrumental") for name in DEMANDS])
        for seed in range(6):
            before, after = (self.drawn(plain, seed), self.drawn(laid, seed))
            self.assertTrue(torch.equal(after.weights, asked))
            self.assertTrue(
                any(
                    torch.allclose(before.stems[BAND], band, atol=1e-06)
                    for band in (after.stems[BAND], after.stems[BAND].flip(0))
                )
            )
            self.assertFalse(after.notes["laid"]["of"].startswith(after.song))
            own = after.stems[0] - (
                before.stems[:BAND].sum(0) if after.notes["laid"]["beside"] else 0
            )
            self.assertGreater(float(own.square().mean()), 1e-06)

    def test_solos_and_voices_are_laid_as_often_as_loud_and_as_narrow(self) -> None:
        laid = self.examples(laid=1.0)
        notes = [self.drawn(laid, seed).notes["laid"] for seed in range(60)]
        count = Counter(note["voice"] for note in notes)
        self.assertGreater(min(count.values()), 18)
        for voice in (True, False):
            level = [note["db"] for note in notes if note["voice"] == voice]
            self.assertAlmostEqual(float(np.mean(level)), -3.5, delta=2.5)
        solo = self.examples(laid=1.0, laid_voice=0.0, laid_beside=0.0)
        whole, band = (
            self.drawn(solo, 3).stems[BAND],
            self.drawn(self.examples(), 3).stems[BAND],
        )
        alone = whole - band
        self.assertLess(float((alone[0] - alone[1]).abs().max()), 1e-05)

    def test_phrases_have_pauses_and_begin_softly(self) -> None:
        laid = in_phrases(
            torch.ones(2, 30 * RATE),
            60 * RATE,
            (1.0, 8.0),
            (0.2, 2.0),
            np.random.default_rng(1),
        )
        sounds = float((laid > 0).float().mean())
        self.assertGreater(sounds, 0.6)
        self.assertLess(sounds, 0.95)
        self.assertLess(float(laid.diff().abs().max()), 0.001)


if __name__ == "__main__":
    unittest.main()
