from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import soundfile as sf

import musetric_toolkit.stem_training.kept_voices as asked
from musetric_toolkit.stem_training import (
    kept_back,
    noise_lesson,
    train,
    train_loudness,
    verify,
)
from musetric_toolkit.stem_training.kept_voices import kept_voices

MARKED = [{"song": "reserve", "singer": "Singer 9 of EMVD", "only": "for testing"}]


class KeptVoicesTests(unittest.TestCase):

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        listed = pathlib.Path(folder.name) / "outlook.json"
        listed.write_text(json.dumps({"recordings": MARKED}), encoding="utf-8")
        patched = mock.patch(
            "musetric_toolkit.stem_training.kept_voices.OUTLOOK", listed
        )
        patched.start()
        self.addCleanup(asked.marked.cache_clear)
        self.addCleanup(patched.stop)
        asked.marked.cache_clear()

    def test_a_row_of_the_metal_singers_has_to_say_which_one(self) -> None:
        for word in (
            "Extreme Metal Vocals Dataset",
            "https://zenodo.org/records/17813678",
            "a singer of EMVD",
        ):
            self.assertEqual(kept_voices({"singer": word}), [word])


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        for module, attribute, name in (
            (verify, "CATALOG", ""),
            (verify, "DATA", ""),
            (verify, "AUTHORS_FILE", "authors.json"),
            (train, "SONGS", "songs.json"),
            (train, "AUTHORS", "authors.json"),
            (train_loudness, "AUTHORS_FILE", "authors.json"),
            (noise_lesson, "CATALOG", ""),
            (kept_back, "AUTHORS_FILE", "authors.json"),
            (kept_back, "GUARD", "second_guard.json"),
            (asked, "OUTLOOK", "outlook.json"),
        ):
            self.enterContext(mock.patch.object(module, attribute, self.root / name))
        self.addCleanup(verify.refresh_reservations)
        noise_lesson.policy.cache_clear()
        self.addCleanup(noise_lesson.policy.cache_clear)
        self.write(
            "noise_sides", {"listened to, never learned from or tested with": []}
        )
        self.plan = train.Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1)
        path = self.root / "voice.flac"
        sf.write(path, np.zeros(4410), 44100)
        self.stem = dict(
            file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
        self.row = dict(
            song="one",
            singer="singer",
            heard=dict(voices=["maker"], band=[]),
            stems=dict(dry_lead=self.stem),
        )
        self.write("songs", [self.row])
        self.write("second_guard", [])
        self.write("outlook", dict(recordings=[]))
        self.write(
            "authors",
            [
                dict(author="maker", state="read and nothing found"),
                dict(author="another", also=["another name"], state="held"),
                dict(author="third", state="forbids"),
            ],
        )

    def write(self, name: str, value: object) -> pathlib.Path:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_loudness_checks_both_sources_before_loading_audio(self) -> None:
        good = dict(person="maker", half="learning", song="song")
        check = train_loudness.learning_rows
        self.assertEqual(check([good], []), [good])
        for name in ("another_NAME", "third", "missing"):
            other = {**good, "people": ["maker", name]}
            with self.assertRaisesRegex(SystemExit, "not cleared"):
                check([other], [])
            with self.assertRaisesRegex(SystemExit, "not cleared"):
                check([good], [other])
        with self.assertRaisesRegex(SystemExit, "both sides"):
            check([good], [dict(person="MAKER", half="testing")])
        self.write("second_guard", [dict(sha256=self.stem["sha256"])])
        with self.assertRaisesRegex(SystemExit, "second guard"):
            check([good], [{**good, **self.stem}])
        self.write("outlook", dict(recordings=[dict(song="song", only="testing")]))
        with self.assertRaisesRegex(SystemExit, "testing only"):
            check([good], [])

    def test_refresh_reserved_digest_after_an_earlier_check(self) -> None:
        self.assertEqual(verify.verify(), dict(songs=1, stems=1))
        self.assertEqual(train.songs_of(self.plan), [self.row])
        self.write("second_guard", [dict(sha256=self.stem["sha256"])])
        with self.assertRaisesRegex(ValueError, "reserved"):
            verify.verify()
        with self.assertRaisesRegex(SystemExit, "second guard"):
            train.songs_of(self.plan)

    def test_reserved_voice_cannot_be_renamed_in_an_alternative_list(self) -> None:
        self.assertEqual(verify.verify(), dict(songs=1, stems=1))
        self.write("outlook", dict(recordings=[dict(singer="SINGER", only="test")]))
        path = self.write("other", [{**self.row, "singer": "another voice"}])
        with self.assertRaisesRegex(ValueError, "reserved"):
            verify.verify(path)
        with self.assertRaisesRegex(SystemExit, "testing only"):
            train.songs_of(replace(self.plan, listed=str(path)))

    def test_both_credit_lists_apply_to_short_and_long_runs(self) -> None:
        for name in ("ANOTHER_NAME", "third"):
            blocked = {**self.row, "heard": dict(voices=[name], band=[])}
            for main, other in ((blocked, self.row), (self.row, blocked)):
                self.write("songs", [main])
                path = self.write("other", [other])
                with self.assertRaisesRegex(ValueError, "not cleared"):
                    verify.verify(path)
                for steps in (1, 180000):
                    with self.assertRaisesRegex(SystemExit, "not to be learned"):
                        train.songs_of(
                            replace(self.plan, listed=str(path), steps=steps)
                        )

    def test_a_duplicate_cannot_overwrite_a_denied_entry(self) -> None:
        blocked = {**self.row, "heard": dict(voices=["third"], band=[])}
        path = self.write("other", [blocked, self.row])
        with self.assertRaisesRegex(ValueError, "Repeated song"):
            verify.verify(path)
        with self.assertRaisesRegex(ValueError, "Repeated song"):
            train.songs_of(replace(self.plan, listed=str(path)))

    def test_a_held_band_is_dropped_without_the_cleared_voice(self) -> None:
        self.write(
            "songs",
            [
                {
                    **self.row,
                    "heard": dict(voices=["maker"], band=["another"]),
                    "stems": dict(dry_lead=self.stem, instrumental=self.stem),
                }
            ],
        )
        with self.assertRaisesRegex(ValueError, "not cleared"):
            verify.verify()
        self.assertEqual(train.songs_of(self.plan)[0]["stems"], self.row["stems"])


if __name__ == "__main__":
    unittest.main()
