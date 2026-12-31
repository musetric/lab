# ruff: noqa: PLR2004
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training import clean_songs, train
from musetric_toolkit.stem_training.clean_words import fault_of, last_words
from musetric_toolkit.stem_training.examples import FULL, Example, Examples, Recipe
from musetric_toolkit.stem_training.recorded_noises import pure_noises
from musetric_toolkit.stem_training.song_unet import RATE, STEMS
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

BAND, SECONDS = (STEMS.index("instrumental"), 12)
OVER_THE_QUARTER = "musetric_toolkit.stem_training.held_seconds.over_the_quarter"
PARTS = {
    "one": ("dry_lead", "backing", "instrumental"),
    "two": ("dry_lead", "instrumental"),
    "guest": ("instrumental",),
}


def sha_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CleanTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.root, self.folder, self.made = (
            pathlib.Path(held.name),
            pathlib.Path(held.name) / "clean",
            0,
        )
        self.pins, self.words = ({}, {})
        for name, stems in PARTS.items():
            for stem in stems:
                self.stem(name, stem)
        self.guests = self.root / "guest_bands.json"
        self.guests.write_text(
            json.dumps(
                {
                    "some": [
                        {
                            "name": "guest",
                            "from": 2,
                            **self.pins["guest", "instrumental"],
                            "heard": {"voices": [], "band": []},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.songs = [
            {
                "song": name,
                "singer": name,
                "heard": {"voices": [], "band": []},
                "dry": True,
                "stems": {stem: self.pins[name, stem] for stem in PARTS[name]},
            }
            for name in ("one", "two")
        ]

    def stem(self, name: str, stem: str, seconds: float = SECONDS) -> None:
        self.made += 1
        draw, folder = (np.random.default_rng(self.made), self.folder / name / stem)
        folder.mkdir(parents=True, exist_ok=True)
        cleaned, taken = (
            np.round(draw.uniform(-size, size, (int(seconds * RATE), 2)) * 2**23)
            / 2**23
            for size in (0.1, 0.001)
        )
        for part, wave in (
            (clean_songs.WAS, cleaned + taken),
            (clean_songs.CLEANED, cleaned),
            (clean_songs.TAKEN, taken),
        ):
            sf.write(folder / part, wave, RATE, subtype="PCM_24")
        original = self.root / f"{name}-{stem}.flac"
        original.write_bytes((folder / clean_songs.WAS).read_bytes())
        self.pins[name, stem] = {
            "file": original.name,
            "sha256": sha_of(original),
            "sounds": 9.0,
        }
        self.words[name, stem] = {
            "song": name,
            "stem": stem,
            "noise": "clean",
            "headphones": "clean",
            "of": sha_of(original),
            "file": sha_of(folder / clean_songs.CLEANED),
            "how": ["measure"],
            "by": "test",
            "at": "now",
        }

    def run_tool(self, out: str = "out", *more: str) -> tuple[dict, str]:
        (self.root / "songs.json").write_text(json.dumps(self.songs), encoding="utf-8")
        (self.folder / "words.jsonl").write_text(
            "".join(json.dumps(word) + "\n" for word in self.words.values()),
            encoding="utf-8",
        )
        told = io.StringIO()
        given = [
            "clean_songs.py",
            str(self.root / "songs.json"),
            str(self.root / out),
            "--folder",
            str(self.folder),
            "--root",
            str(self.root),
            "--guests",
            "some",
            "--window",
            str((4 if more else 2) * RATE),
            *more,
        ]
        with (
            mock.patch.object(sys, "argv", given),
            mock.patch.object(clean_songs, "GUESTS", self.guests),
            contextlib.redirect_stdout(told),
        ):
            clean_songs.main()
        return (
            {
                path.stem: json.loads(path.read_text(encoding="utf-8"))
                for path in (self.root / out).iterdir()
            },
            told.getvalue(),
        )

    def refused(self, *expected: str) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.run_tool()
        for part in expected:
            self.assertIn(part, str(caught.exception))
        self.assertFalse((self.root / "out").exists())

    def examples(self, lists: dict, recipe: Recipe | None = None, **given) -> Examples:
        return Examples(
            lists["songs"],
            self.root,
            recipe or Recipe(),
            torch.device("cpu"),
            guests=lists["guests"]["some"],
            **given,
        )


class ListTests(CleanTests):

    def test_a_song_goes_without_its_lead_and_stays_without_the_rest(self) -> None:
        self.words["one", "backing"]["headphones"] = "not known"
        del self.words["one", "instrumental"]
        self.words["two", "dry_lead"]["noise"] = "not clean"
        lists, told = self.run_tool()
        self.assertEqual([song["song"] for song in lists["songs"]], ["one"])
        row, band = (lists["songs"][0], sf.read(self.root / "one-instrumental.flac")[0])
        self.assertEqual(list(row["stems"]), ["dry_lead"])
        self.assertAlmostEqual(
            row["band_was"]["rms"], float(np.sqrt(np.square(band).mean())), places=6
        )
        self.assertEqual(row["band_was"]["samples"], len(band))
        for line in (
            "without two: dry_lead: noise: not clean",
            "without one backing: headphones: not known",
            "without one instrumental: no word",
        ):
            self.assertIn(line, told)

    def test_held_seconds_leave_the_song_and_a_voice_with_a_quarter_held_goes(
        self,
    ) -> None:
        def held(voice, last):
            return {"voice": voice, "from": 1.0, "to": last, "reason": "a hole"}

        with mock.patch(
            "musetric_toolkit.stem_training.held_seconds.listed",
            return_value=[
                held("one.dry_lead", 1 + 0.2 * SECONDS),
                held("one.backing", 1 + 0.3 * SECONDS),
            ],
        ):
            with mock.patch(OVER_THE_QUARTER, return_value={}):
                self.refused("of one.backing is held", "over the quarter")
            with mock.patch(OVER_THE_QUARTER, return_value={"one.backing": "goes"}):
                lists, told = self.run_tool()
            with mock.patch(OVER_THE_QUARTER, return_value={"one.backing": "stays"}):
                stays, _ = self.run_tool("again")
        self.assertEqual(
            [lists["songs"][0]["skipped"], "skipped" in lists["songs"][1]],
            [[[1.0, 1 + 0.2 * SECONDS]], False],
        )
        self.assertNotIn("backing", lists["songs"][0]["stems"])
        self.assertIn("backing", stays["songs"][0]["stems"])
        self.assertIn("without one backing: 30% of its singing is held", told)

    def test_places_that_are_out_leave_the_whole_song(self) -> None:
        self.words["one", "dry_lead"]["out"] = [[3.0, 4.0, "a word"], [9.0, 9.5]]
        self.words["one", "backing"]["out"] = [[3.5, 5.0]]
        self.words["two", "dry_lead"]["out"] = [
            [float(at), at + 0.1] for at in range(1, SECONDS)
        ]
        self.words["guest", "instrumental"]["out"] = [[1.0, 1.5], [6.0, 7.0]]
        lists, told = self.run_tool()
        self.assertEqual([song["song"] for song in lists["songs"]], ["one"])
        self.assertEqual(lists["songs"][0]["skipped"], [[3.0, 5.0], [9.0, 9.5]])
        self.assertIn("without two: no window is free", told)
        self.assertEqual(lists["guests"]["some"][0]["silent"], [[4.0, 5.0]])
        example = self.examples(lists).plain(0)
        self.assertEqual(
            float(example.stems[:, :, 3 * RATE : 5 * RATE].abs().max()), 0.0
        )

    def with_seconds(
        self,
        kinds: dict[str, list[tuple[int, int, str]]],
        changes: dict[str, dict] | None = None,
    ) -> tuple[dict, str]:
        folder = self.root / "mask"
        folder.mkdir(exist_ok=True)
        rows = [
            ("voice", "from", "to", "kind"),
            *((voice, *row) for voice, stretches in kinds.items() for row in stretches),
        ]
        voices = [("voice", "song", "stem", "group", "of", "layer")]
        for voice in kinds:
            song, _, stem = voice.partition(".")
            voices.append(
                tuple(
                    {
                        "voice": voice,
                        "song": song,
                        "stem": stem,
                        "group": "may teach",
                        "of": self.words[song, stem]["of"],
                        "layer": "",
                        **(changes or {}).get(voice, {}),
                    }.values()
                )
            )
        for name, listed in (("seconds-1.tsv", rows), ("voices-1.tsv", voices)):
            (folder / name).write_text(
                "".join("\t".join(map(str, row)) + "\n" for row in listed),
                encoding="utf-8",
            )
        return self.run_tool(
            "out",
            "--single-seconds",
            str(folder / "seconds-1.tsv"),
            "--tops",
            str(self.root / "tops.json"),
        )

    SUNG = [  # noqa: RUF012
        (0, 2, "rest music"),
        (2, 5, "strict"),
        (5, 6, "out"),
        (6, SECONDS, "strict"),
    ]

    def test_single_seconds_leave_the_loss_and_no_window_is_thrown_away(self) -> None:
        self.words["one", "dry_lead"]["out"] = [[3.0, 4.0]]
        kinds = {
            "one.dry_lead": self.SUNG,
            "one.backing": [
                (0, 8, "strict"),
                (8, 9, "soft by the band"),
                (9, SECONDS, "strict"),
            ],
            "two.dry_lead": [(0, SECONDS, "out")],
        }
        held = [
            {
                "voice": "one.instrumental",
                "from": 10.0,
                "to": 10.5,
                "reason": "a singer",
            }
        ]
        (self.root / "tops.json").write_text(
            json.dumps(
                [
                    {
                        "song": "one",
                        "stem": "dry_lead",
                        "of": self.words["one", "dry_lead"]["of"],
                        "top_hz": 16000,
                        "once_compressed": True,
                    }
                ]
            ),
            encoding="utf-8",
        )
        with mock.patch(
            "musetric_toolkit.stem_training.held_seconds.listed", return_value=held
        ):
            lists, told = self.with_seconds(kinds)
        self.assertIn("without two: no window has 3 s that count", told)
        row = lists["songs"][0]
        self.assertNotIn("skipped", row)
        self.assertEqual(
            [row["dropped"], row["soft"], row["silent"], row["tops"]],
            [
                [[1.7, 2.0], [5.0, 6.0], [10.0, 10.5]],
                [[8.0, 9.0]],
                {"dry_lead": [[0.0, 2.0]]},
                {"dry_lead": 16000},
            ],
        )
        example = self.examples(lists).plain(0)
        self.assertEqual(example.dropped[1], (5 * RATE, 6 * RATE))
        self.assertGreater(
            float(example.stems[0, :, 5 * RATE : 6 * RATE].abs().max()), 0
        )
        self.assertEqual(float(example.stems[0, :, RATE // 2 : RATE].abs().max()), 0)

    def test_a_voice_whose_seconds_nobody_read_or_that_may_not_teach_stays_out(
        self,
    ) -> None:
        whole = [(0, SECONDS, "strict")]
        lists, told = self.with_seconds(
            {"one.dry_lead": whole, "two.dry_lead": whole},
            {"two.dry_lead": {"group": "cannot be asked"}},
        )
        self.assertEqual(
            [list(song["stems"]) for song in lists["songs"]],
            [["dry_lead", "instrumental"]],
        )
        self.assertIn(
            "without one backing: nobody has asked which of its seconds count", told
        )
        self.assertIn("without two: dry_lead: headphones: cannot be asked", told)

    def test_seconds_read_on_another_file_or_after_a_layer_do_not_count(self) -> None:
        kinds = {
            f"{song}.dry_lead": [(0, SECONDS, "strict")] for song in ("one", "two")
        }
        self.words["two", "dry_lead"]["layer"] = "layers-1"
        lists, told = self.with_seconds(
            kinds,
            {
                "one.dry_lead": {"layer": "layers-1"},
                "two.dry_lead": {"layer": "layers-1"},
            },
        )
        self.assertEqual([song["song"] for song in lists["songs"]], ["two"])
        self.assertIn(
            "without one: dry_lead: its seconds count only once layers-1 is out of it",
            told,
        )

    def test_a_voice_that_ends_low_sings_over_its_own_band_or_not_at_all(self) -> None:
        kinds = {
            f"{song}.dry_lead": [(0, SECONDS, "strict")] for song in ("one", "two")
        }
        rows = [
            {
                "song": song,
                "stem": "dry_lead",
                "of": self.words[song, "dry_lead"]["of"],
                "top_hz": 11250,
                "only_own_band": True,
            }
            for song in ("one", "two")
        ]
        (self.root / "tops.json").write_text(json.dumps(rows), encoding="utf-8")
        self.words["two", "instrumental"]["noise"] = "not known"
        lists, told = self.with_seconds(kinds)
        self.assertEqual([song["song"] for song in lists["songs"]], ["one"])
        self.assertIn(
            (
                "without two: dry_lead may sing only over its own "
                "band, and that is not clean"
            ),
            told,
        )
        for own, strange in ((True, 0), (False, 5)):
            lists["songs"][0]["only_own_band"] = own
            examples = self.examples(lists)
            self.assertEqual(
                sum(
                    "band"
                    in examples.plain(
                        0, visits=np.random.default_rng(step), strange_bands=1.0
                    ).notes
                    for step in range(5)
                ),
                strange,
            )

    def test_a_band_that_is_not_found_is_told_with_the_seconds_that_went(self) -> None:
        self.words["one", "dry_lead"] |= {
            "headphones": "none nearer than 57 dB",
            "apart_db": {"250 to 500 Hz": 57, "500 to 1000 Hz": 60},
            "not_read": ["under 250 Hz"],
            "out": [[1.0, 2.0], [1.5, 3.5]],
        }
        lists, told = self.run_tool()
        self.assertIn(
            (
                "one dry_lead: none nearer than 57 dB, 2.5 s out "
                "beside 9 s of sound, not read under 250 Hz"
            ),
            told,
        )
        self.assertEqual(lists["songs"][0]["skipped"], [[1.0, 3.5]])


class WordTests(unittest.TestCase):
    WORD = {  # noqa: RUF012
        "song": "a",
        "stem": "dry_lead",
        "noise": "clean",
        "headphones": "clean",
        "of": "1",
        "file": "2",
        "how": [],
        "by": "",
        "at": "2026-12-30 18:00",
    }

    def test_only_two_clean_words_are_clean(self) -> None:
        self.assertEqual(fault_of(self.WORD), "")
        self.assertEqual(
            fault_of({**self.WORD, "stem": "instrumental", "headphones": "none"}), ""
        )
        for word in (
            None,
            *(
                {**self.WORD, asked: answer}
                for asked in ("noise", "headphones")
                for answer in ("not clean", "not known", "not asked", "none")
            ),
        ):
            self.assertTrue(fault_of(word), word)
        self.assertTrue(
            fault_of({**self.WORD, "stem": "instrumental", "noise": "none"})
        )

    def not_found(self, *apart_db: float | None, says: str | None = None) -> dict:
        ranges = dict(
            zip(
                ("60 to 500 Hz", "500 to 4000 Hz", "4000 to 16000 Hz"),
                apart_db,
                strict=True,
            )
        )
        return {
            **self.WORD,
            "headphones": says
            or f"none nearer than {min(one for one in apart_db if one is not None):g} dB",  # noqa: E501
            "apart_db": ranges,
            "not_read": ["under 60 Hz"],
            "out": [],
        }

    def test_a_band_that_is_not_found_is_free_by_its_worst_range(self) -> None:
        self.assertEqual(fault_of(self.not_found(80, 50, 66)), "")
        self.assertEqual(fault_of(self.not_found(80, 50.1, 66)), "")
        self.assertEqual(
            fault_of(self.not_found(80, 49.9, 66)),
            "headphones: none nearer than 49.9 dB",
        )
        self.assertEqual(
            fault_of(self.not_found(80, None, 66)),
            "headphones: none nearer than 66 dB, not known from 500 to 4000 Hz",
        )
        self.assertTrue(
            fault_of({**self.not_found(80, 90, 85), "noise": "none nearer than 80 dB"})
        )

    def test_a_distance_from_before_the_recount_is_not_known(self) -> None:
        before = {**self.not_found(80, 90, 85), "at": "2026-12-30 11:11"}
        self.assertEqual(
            fault_of(before),
            "headphones: not known, its distance was told too far away",
        )
        self.assertEqual(fault_of({**before, "at": "2026-12-30 15:30"}), "")
        self.assertEqual(fault_of({**self.WORD, "at": "2026-12-30 11:11"}), "")

    def test_the_number_of_all_ranges_together_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "words.jsonl"
            path.write_text(json.dumps(self.not_found(80, 40, 66)), encoding="utf-8")
            self.assertEqual(
                last_words(path)["a", "dry_lead"]["headphones"],
                "none nearer than 40 dB",
            )

            def without(gone):
                return {
                    key: held
                    for key, held in self.not_found(80, 60, 66).items()
                    if key != gone
                }

            for wrong in (
                without("apart_db"),
                without("not_read"),
                {**without("apart_db"), "apart_db": {}},
                self.not_found(80, 40, 66, says="none nearer than 62 dB"),
                self.not_found(80, 60, 66, says="none nearer than dB"),
                self.not_found(80, 60, 66, says="none nearer than 60 dB or so"),
                {**self.not_found(80, 60, 66), "noise": "none nearer than 60 dB"},
            ):
                path.write_text(json.dumps(wrong), encoding="utf-8")
                with self.assertRaises(ValueError):
                    last_words(path)

    def test_who_sang_alone_by_the_authors_account_is_free_when_the_rests_hold_nothing(
        self,
    ) -> None:
        alone = {
            **self.WORD,
            "headphones": "sang alone, by the authors' account",
            "source": "their paper, section 3.2",
            "in_the_rests": "nothing",
        }
        self.assertEqual(fault_of(alone), "")
        self.assertEqual(
            fault_of({**alone, "in_the_rests": "strokes of a metronome"}),
            "headphones: strokes of a metronome in the rests",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "words.jsonl"
            path.write_text(json.dumps(alone), encoding="utf-8")
            self.assertEqual(last_words(path)["a", "dry_lead"], alone)
            for gone in ("source", "in_the_rests"):
                path.write_text(
                    json.dumps(
                        {key: held for key, held in alone.items() if key != gone}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    last_words(path)

    def test_the_last_word_holds_and_a_strange_one_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "words.jsonl"
            path.write_text(
                "".join(
                    json.dumps({**self.WORD, "noise": noise}) + "\n"
                    for noise in ("clean", "not clean")
                ),
                encoding="utf-8",
            )
            self.assertEqual(last_words(path)["a", "dry_lead"]["noise"], "not clean")
            for wrong in (
                {**self.WORD, "noise": "Clean"},
                {key: held for key, held in self.WORD.items() if key != "file"},
            ):
                path.write_text(json.dumps(wrong), encoding="utf-8")
                with self.assertRaises(ValueError):
                    last_words(path)


class TrainerTests(CleanTests):

    def plan(self, *given: str, recipe: dict | None = None) -> train.Plan:
        out = self.root / "out"
        return train.planned(
            train.options().parse_args(
                [
                    str(self.root / "run"),
                    "--list",
                    str(out / "songs.json"),
                    "--guest-list",
                    str(out / "guests.json"),
                    "--clean-words",
                    str(out / "words.json"),
                    "--recipe",
                    json.dumps({"guests": "some"} | (recipe or {})),
                    *given,
                ]
            )
        )

    def test_the_words_go_with_their_list_and_the_noise_with_the_words(self) -> None:
        self.run_tool()
        bank = self.root / "bank.json"
        bank.write_text(json.dumps({"pieces": [], "single": []}), encoding="utf-8")
        self.plan(
            "--plain",
            "--noise",
            "0.1",
            "--noise-bank",
            str(bank),
            recipe={"noise": 0.3},
        )
        for given, recipe in (
            ((), {}),
            (("--plain", "--noises", str(bank)), {}),
            (("--plain", "--noise-bank", str(bank)), {}),
            (("--plain", "--noise", "0.1", "--noise-bank", str(bank)), {}),
        ):
            with self.assertRaises(SystemExit):
                self.plan(*given, recipe=recipe)
        with self.assertRaises(SystemExit):
            train.planned(
                train.options().parse_args(
                    [
                        str(self.root / "run"),
                        "--plain",
                        "--noise",
                        "0.1",
                        "--noise-bank",
                        str(bank),
                        "--recipe",
                        json.dumps({"noise": 0.3}),
                    ]
                )
            )


class PlainTests(CleanTests):

    def drawn(
        self, examples: Examples, index: int, step: int, strange: float = 0.0
    ) -> Example:
        return examples.plain(
            index,
            *(np.random.default_rng([kind, step]) for kind in (1,)),
            visits=np.random.default_rng([2, step]),
            strange_bands=strange,
            noising=np.random.default_rng([3, step]),
        )

    def test_a_band_that_is_not_clean_gives_its_place_and_its_loudness_away(
        self,
    ) -> None:
        whole, _ = self.run_tool("whole")
        del self.words["one", "instrumental"]
        self.songs[0]["gain_db"] = -6.0
        lists, _ = self.run_tool()
        examples, before = (self.examples(lists), self.examples(whole))
        guest = examples.guests[0][1].float() / FULL
        for step in range(4):
            example = self.drawn(examples, 0, step)
            self.assertEqual(example.notes["band"], "guest")
            band, was = (
                example.stems[BAND],
                sf.read(self.root / "one-instrumental.flac")[0],
            )
            self.assertAlmostEqual(
                float(band.square().mean().sqrt()),
                float(np.sqrt(np.square(was).mean())) * 10 ** (-6 / 20),
                delta=1e-05,
            )
            self.assertGreater(
                float(
                    torch.corrcoef(
                        torch.stack(
                            (
                                band.flatten(),
                                guest.repeat(1, 2)[:, : band.shape[1]].flatten(),
                            )
                        )
                    )[0, 1]
                ),
                0.999,
            )
            self.assertGreater(float(example.stems[0].abs().max()), 0.01)
            self.assertTrue(
                torch.equal(
                    self.drawn(examples, 1, step, 0.5).stems,
                    self.drawn(before, 1, step, 0.5).stems,
                )
            )
        self.assertEqual(float(examples.plain(0).stems[BAND].abs().max()), 0.0)
        with self.assertRaises(ValueError):
            Examples(lists["songs"], self.root, Recipe(), torch.device("cpu"))

    def test_noise_is_laid_over_songs_as_they_are_and_asked_for(self) -> None:
        lists, _ = self.run_tool()
        draw = torch.Generator().manual_seed(5)
        recorded = {
            "steady": [
                (name, torch.randn(2, 2 * RATE, generator=draw))
                for name in ("hiss", "hum")
            ],
            "single": [],
        }
        plain, noisy = (
            self.examples(lists),
            self.examples(lists, Recipe(noise=0.5), recorded=recorded),
        )
        kinds, laid = (set(), 0)
        for step in range(24):
            before, after = (
                self.drawn(plain, step % 2, step, 0.3),
                self.drawn(noisy, step % 2, step, 0.3),
            )
            self.assertIsNone(before.noise)
            self.assertTrue(after.asks_noise)
            self.assertTrue(torch.equal(before.stems[:BAND], after.stems[:BAND]))
            self.assertTrue(
                torch.allclose(
                    after.stems[BAND] - after.noise, before.stems[BAND], atol=1e-06
                )
            )
            self.assertEqual(
                {key: note for key, note in after.notes.items() if key != "noise"},
                before.notes,
            )
            if "noise" not in after.notes:
                self.assertEqual(float(after.noise.abs().max()), 0.0)
                self.assertTrue(torch.equal(before.stems, after.stems))
                continue
            laid += 1
            kinds.add(after.notes["noise"]["kind"])
            level = 10 * float(
                torch.log10(
                    after.noise.square().mean() / before.stems.sum(0).square().mean()
                )
            )
            self.assertAlmostEqual(level, after.notes["noise"]["db"], delta=1.0)
        self.assertTrue(6 <= laid <= 18, laid)
        self.assertEqual(kinds, {"hiss", "hum"})

    def test_beside_a_voice_with_a_noise_of_its_own_none_is_laid(self) -> None:
        lists, _ = self.run_tool()
        recorded = {
            "steady": [
                (
                    "hiss",
                    torch.randn(
                        2, 2 * RATE, generator=torch.Generator().manual_seed(5)
                    ),
                )
            ],
            "single": [],
        }
        examples = self.examples(
            lists,
            Recipe(noise=1.0),
            recorded=recorded,
            noisy={
                "one": {"dry_lead": False, "backing": False},
                "two": {"dry_lead": True},
            },
        )
        for index, asked in ((0, True), (1, False)):
            example = self.drawn(examples, index, 1)
            self.assertEqual(
                (
                    example.asks_noise,
                    "noise" in example.notes,
                    float(example.noise.abs().max()) > 0,
                ),
                (asked,) * 3,
            )


class NoisePiecesTests(CleanTests):

    def row(self, start: float, end: float, **changes) -> dict:
        return {
            "song": "one",
            "track": "dry_lead",
            "kind": "hiss",
            "half": "learning",
            "steady": True,
            "from": start,
            "to": end,
            **self.pins["one", "dry_lead"],
            **changes,
        }

    def test_the_pieces_of_a_recording_are_one_noise(self) -> None:
        found = pure_noises(
            [
                self.row(1.0, 2.0),
                self.row(4.0, 4.6),
                self.row(6.0, 6.5, kind="hum"),
                self.row(8.0, 8.1, kind="knock", steady=False),
            ],
            self.root,
            None,
        )
        self.assertEqual([name for name, _ in found["steady"]], ["one dry_lead hiss"])
        self.assertEqual([name for name, _ in found["single"]], ["one dry_lead knock"])
        wave = found["steady"][0][1]
        self.assertAlmostEqual(wave.shape[1] / RATE, 1.6 - 0.075, delta=0.03)
        level = wave.square().mean(0).unfold(0, RATE // 20, RATE // 20).mean(1).sqrt()
        self.assertLess(float(level.max() / level.min()), 1.1)

    def test_what_is_for_testing_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            pure_noises([self.row(1.0, 2.0, half="testing")], self.root, None)


if __name__ == "__main__":
    unittest.main()
