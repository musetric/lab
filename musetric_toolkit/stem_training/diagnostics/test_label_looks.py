from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from musetric_toolkit.stem_training.diagnostics import label_audit as audit
from musetric_toolkit.stem_training.diagnostics import label_looks as looks
from musetric_toolkit.stem_training.examples import decibels
from musetric_toolkit.stem_training.song_unet import RATE, SongUNet, SongUNetConfig

HALVES = 60
YOUNG, LATE = "full/weights-0010000.pt", "full/weights-0060000.pt"
FREE, SHORT = 5.0, 0.5


def sounds(*parts: tuple[int, int, int, float]) -> torch.Tensor:
    stems = torch.zeros(5, 2, HALVES * audit.HALF)
    for stem, start, end, db in parts:
        noise = torch.randn(
            (end - start) * audit.HALF, generator=torch.Generator().manual_seed(stem)
        )
        stems[stem, :, start * audit.HALF : end * audit.HALF] = noise * decibels(db)
    return stems


class PlaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stems = sounds((0, 20, 40, 0), (2, 24, 40, -6), (4, 0, 60, 0))

    def test_what_was_asked_before_is_taken_away(self) -> None:
        row = {"song": "h08", "kind": audit.IN_BAND, "from": 200.0, "to": 204.0}
        asked = [
            {
                "song": "h08",
                "from": "3:12",
                "to": "4:02",
                "kinds": [audit.IN_BAND],
                "why": "a solo",
            }
        ]
        self.assertEqual(looks.explained(row, asked), "a solo")
        self.assertIsNone(looks.explained({**row, "from": 100.0, "to": 104.0}, asked))
        self.assertIsNone(looks.explained({**row, "kind": audit.SWAPPED}, asked))

    def test_what_was_said_of_a_place_stands_beside_it(self) -> None:
        lead = {"song": "a", "track": "dry_lead", "source": "round 27"}
        table = {
            "heard": [
                {
                    **lead,
                    "where": "whole track",
                    "heard": [],
                    "words": "A clean recording",
                },
                {
                    **lead,
                    "where": "place",
                    "from": 40,
                    "to": 50,
                    "heard": ["breath, mouth"],
                    "words": "",
                },
            ],
            "places": [
                {**lead, "from": 10.0, "to": 13.0, "answer": "only voice"},
                {**lead, "from": 20.0, "to": 23.0, "answer": "don't know"},
            ],
        }
        first = [
            {"source": "round 4", "songs": ["a"], "words": "instrumental without voice"}
        ]
        row = {
            "song": "a",
            "kind": audit.TO_BAND,
            "voice": "lead",
            "from": 11.0,
            "to": 14.0,
        }
        self.assertEqual(
            looks.by_ear(row, [table], first), (looks.JUDGED, "only voice", "round 27")
        )
        self.assertEqual(
            looks.by_ear({**row, "from": 41.0, "to": 44.0}, [table], first)[:2],
            (looks.JUDGED, "breath, mouth"),
        )
        self.assertEqual(
            looks.by_ear({**row, "from": 20.0, "to": 23.0}, [table], first)[:2],
            (looks.HEARD_WHOLE, "A clean recording"),
        )
        self.assertEqual(
            looks.by_ear({**row, "voice": "harmony"}, [table], first),
            (looks.NOBODY, "", ""),
        )
        band = {"song": "a", "kind": audit.IN_BAND, "from": 11.0, "to": 14.0}
        self.assertEqual(
            looks.by_ear(band, [table], first),
            (looks.NOBODY, "instrumental without voice", "round 4"),
        )
        clean = {
            "heard": [
                {
                    "song": "a",
                    "track": looks.ALL_STEMS,
                    "where": "whole track",
                    "words": "clean",
                    "source": "round 9",
                }
            ]
        }
        self.assertEqual(
            looks.by_ear(band, [table, clean], first)[0], looks.HEARD_WHOLE
        )
        self.assertEqual(
            looks.by_ear({**band, "kind": audit.WET}, [clean], first)[0], looks.NOBODY
        )

    def test_who_leads_counts_for_the_song_and_only_there(self) -> None:
        table = {
            "heard": [
                {
                    "song": "a",
                    "track": looks.WHO_LEADS,
                    "where": "whole track",
                    "words": "the lead",
                    "source": "lead check",
                },
                {
                    "song": "a",
                    "track": "dry_lead",
                    "where": "whole track",
                    "words": "quiet music",
                    "source": "round 27",
                },
            ]
        }
        row = {"song": "a", "kind": audit.SWAPPED, "from": 11.0, "to": 14.0}
        self.assertEqual(
            looks.by_ear(row, [table], []), (looks.LEADS, "the lead", "lead check")
        )
        self.assertEqual(
            looks.by_ear({**row, "kind": audit.TO_BAND, "voice": "lead"}, [table], [])[
                0
            ],
            looks.HEARD_WHOLE,
        )
        self.assertEqual(
            looks.by_ear({**row, "song": "b"}, [table], [])[0], looks.NOBODY
        )

    def test_a_song_played_higher_comes_back_to_its_place(self) -> None:
        moment, heard = torch.arange(6 * RATE) / RATE, []
        tone = torch.sin(2 * torch.pi * 440 * moment) * (moment.int() // 2 == 1)
        mix = torch.stack((tone, 0.5 * tone))

        def separate(sound: torch.Tensor) -> torch.Tensor:
            size = torch.fft.rfft(sound[0]).abs()
            heard.append(float(size.argmax()) * RATE / sound.shape[1])
            return torch.stack((sound, -sound))

        found = looks.played_higher(mix, 4.0, separate)
        self.assertEqual(found.shape, (2, *mix.shape))
        self.assertAlmostEqual(12 * np.log2(heard[0] / 440), 4, delta=0.25)
        self.assertLess(
            float((found[0] - mix).square().sum() / mix.square().sum()), 1e-3
        )
        self.assertLess(float((found[0] + found[1]).abs().max()), 1e-5)

    def test_planted_voices_lie_in_band_alone_at_their_level(self) -> None:
        singers = {"other": sounds((0, 0, 60, -3))[0], "made": self.stems[0]}
        planted, plants = looks.with_voices("made", self.stems, singers)
        again, same = looks.with_voices("made", self.stems, singers)
        self.assertTrue(plants)
        self.assertEqual(plants, same)
        self.assertTrue(torch.equal(planted, again))
        for plant in plants:
            place = slice(
                int(plant["from"] * 2) * audit.HALF, int(plant["to"] * 2) * audit.HALF
            )
            laid = planted[4, :, place] - self.stems[4, :, place]
            self.assertEqual(float(self.stems[:4, :, place].abs().max()), 0)
            self.assertEqual(plant["voice_of"], "other")
            self.assertAlmostEqual(
                float(
                    10
                    * torch.log10(
                        laid.square().mean() / self.stems[4, :, place].square().mean()
                    )
                ),
                plant["db"],
                delta=0.1,
            )

    def test_a_made_room_goes_into_the_lead_alone(self) -> None:
        fades = torch.exp(-3 * torch.arange(2 * RATE) / RATE)
        echo = fades * torch.randn(2, 2 * RATE, generator=torch.Generator())
        rooms = [("a room", [(3.0, echo)])]
        with mock.patch.object(looks, "rooms_for", lambda _: rooms):
            wet, _ = looks.with_a_room("made", self.stems)
        self.assertTrue(torch.equal(wet[1:], self.stems[1:]))
        laid = wet[0] - self.stems[0]
        self.assertAlmostEqual(
            float(10 * torch.log10(laid.square().sum() / self.stems[0].square().sum())),
            looks.ROOM_DB,
            delta=0.1,
        )

    def test_several_windows_at_once_say_the_same(self) -> None:
        torch.manual_seed(0)
        model = SongUNet(SongUNetConfig(width=8, heads=2, depth=1)).eval()
        song = torch.randn(2, 30 * 44100) * 0.1
        with torch.inference_mode():
            one, four = model.separate(song), model.separate(song, batch=4)
        self.assertLess(float((one - four).abs().max()), 1e-4)


class BenchTests(unittest.TestCase):
    def test_who_has_learned_a_song_by_heart_does_not_judge_it(self) -> None:
        with mock.patch.object(looks, "learned_songs", lambda _: {"old": {}}):
            bench, strangers = (
                looks.Bench([YOUNG, LATE], alone, LATE) for alone in (False, True)
            )
        self.assertEqual(
            (bench.judges("old"), bench.judges("new")),
            (["full-10000"], ["full-10000", "full-60000"]),
        )
        self.assertEqual(
            (strangers.judges("old"), strangers.judges("new")),
            ([], ["full-10000", "full-60000"]),
        )

    def test_other_judges_than_those_of_the_list_have_no_late_one(self) -> None:
        with mock.patch.object(looks, "learned_songs", lambda _: {"old": {}}):
            bench = looks.Bench(["other/weights-0003000.pt"], False, LATE)
        self.assertEqual(bench.judges("old"), ["other-3000"])

    def test_the_watch_ends_a_look_that_slows_the_run(self) -> None:
        run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with mock.patch.object(looks, "free_gib", return_value=FREE):
            for seconds, stops in ((0.6, False), (1.3, True)):
                (run / "log.jsonl").write_text(
                    json.dumps({"step": 1, "step_seconds": seconds}) + "\n",
                    encoding="utf-8",
                )
                self.assertEqual(looks.Watch(run, 1).why_stop() is not None, stops)
            self.assertEqual(looks.Watch(None, -1).why_stop(), "the time is up")
        with mock.patch.object(looks, "free_gib", return_value=SHORT):
            self.assertIn("0.5 GiB", looks.Watch(None, 1).why_stop())

    def test_what_the_judges_say_is_kept_once_and_with_how_alike_they_are(self) -> None:
        stems = sounds((0, 20, 40, 0), (4, 0, HALVES, 0))
        small = SongUNet(
            SongUNetConfig(
                width=16,
                heads=4,
                depth=1,
                song_width=32,
                song_heads=2,
                song_depth=1,
                voiceless=4,
            )
        )
        torch.nn.init.normal_(small.head[-1].weight, std=0.1)
        self.enterContext(mock.patch.object(looks, "model_of", lambda *_: small))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "songs"
        weights, made = ["run/weights-1.pt", "run/weights-2.pt"], []

        def make() -> tuple[torch.Tensor, list[dict]]:
            made.append(1)
            return stems, [{"song": "made"}]

        for alike in (False, True, True):
            looks.look_at(
                [(folder, "made", make)],
                weights,
                mock.Mock(why_stop=lambda: None),
                torch.device("cpu"),
                1,
                alike,
            )
        with np.load(folder / "alike" / "made.npz") as held:
            self.assertEqual(held["alike"].shape, (HALVES, 2, 2))
            self.assertEqual(held["judges"].tolist(), ["run-1", "run-2"])
        self.assertEqual(len(made), 2)
        self.assertEqual(
            sorted(path.name for path in folder.iterdir()),
            ["alike", "made.json", "run-1", "run-2"],
        )


class SoloTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder / "solo.wav").write_bytes(b"the pinned bytes")
        solo = {
            "kind": "saxophone",
            "sounds": 60,
            "file": "solo.wav",
            "sha256": hashlib.sha256(b"the pinned bytes").hexdigest(),
        }
        table = {
            "instruments": [
                {"kind": "saxophone", "sings": True},
                {"kind": "drums", "sings": False},
            ],
            "solos": [
                {"name": "free", **solo},
                {"name": "learned", "song": "a01", **solo},
                {"name": "drums", **solo, "kind": "drums"},
                {"name": "short", **solo, "sounds": 1},
            ],
        }
        (self.folder / "songs.json").write_text(
            json.dumps([{"song": "a01"}]), encoding="utf-8"
        )
        for name, value in (
            ("DATA", self.folder),
            ("SONGS", self.folder / "songs.json"),
            ("kinds", lambda: table),
            ("read", lambda _: torch.ones(2, RATE)),
        ):
            self.enterContext(mock.patch.object(looks, name, value))

    def test_only_unlearned_instruments_that_can_pass_for_a_voice_are_laid(
        self,
    ) -> None:
        self.assertEqual(list(looks.Solos()), ["free"])

    def test_another_file_under_the_name_of_a_solo_is_refused(self) -> None:
        solos = looks.Solos()
        (self.folder / "solo.wav").write_bytes(b"other bytes")
        with self.assertRaises(SystemExit):
            solos["free"]
