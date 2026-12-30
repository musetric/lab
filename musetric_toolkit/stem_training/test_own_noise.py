from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import tempfile
import types
import unittest
import unittest.mock
from dataclasses import replace

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training import train
from musetric_toolkit.stem_training.examples import FULL, Examples, Recipe, read_file
from musetric_toolkit.stem_training.song_unet import RATE, STEMS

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
BAND, LEAD = (STEMS.index("instrumental"), STEMS.index("dry_lead"))
SECONDS = 20


class OwnNoiseTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.folder.name)
        whole = ("dry_lead", "backing", "instrumental")
        cls.songs = [
            {
                "song": "plain",
                "singer": "a",
                "dry": True,
                "stems": cls.stems("plain", whole),
            },
            {
                "song": "quieter",
                "singer": "b",
                "dry": True,
                "gain_db": -3.7,
                "stems": cls.stems("quieter", whole),
            },
            {
                "song": "away",
                "singer": "c",
                "dry": True,
                "away": {"backing": {"double_harmony": [[2.0, 6.0]]}},
                "stems": cls.stems("away", whole),
            },
            {
                "song": "no band",
                "singer": "d",
                "dry": True,
                "stems": cls.stems("no band", ("dry_lead", "backing")),
            },
        ]
        cls.noises = {
            song["song"]: {
                stem: {
                    **cls.pinned(f"{song['song']}-{stem}-noise", 0.004),
                    "of": song["stems"][stem]["sha256"],
                }
                for stem in ("dry_lead", "backing")
            }
            for song in cls.songs
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    @classmethod
    def pinned(cls, name: str, size: float) -> dict:
        path, seed = (cls.root / f"{name}.flac", list(name.encode()))
        sf.write(
            path,
            np.random.default_rng(seed).uniform(-size, size, (SECONDS * RATE, 2)),
            RATE,
            subtype="PCM_24",
        )
        return {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    @classmethod
    def stems(cls, song: str, names: tuple[str, ...]) -> dict:
        return {
            stem: {**cls.pinned(f"{song}-{stem}", 0.1), "sounds": 60.0}
            for stem in names
        }

    def examples(self, listed: dict | None = None, **changed) -> Examples:
        return Examples(
            self.songs,
            self.root,
            replace(CALM, **changed),
            torch.device("cpu"),
            noises=listed,
        )

    def held(self, at: int) -> list[torch.Tensor]:
        song = self.songs[at]
        return [
            read_file(
                self.root, self.noises[song["song"]][stem], song.get("gain_db", 0.0)
            ).float()
            / FULL
            for stem in ("dry_lead", "backing")
        ]

    def test_the_songs_as_they_are_keep_their_sum_to_the_bit(self) -> None:
        before, after = (self.examples(), self.examples(self.noises))
        for at in range(len(self.songs)):
            one, two = (before.plain(at), after.plain(at))
            whole = [(example.stems.sum(0) * FULL).round() for example in (one, two)]
            self.assertTrue(torch.equal(*whole), self.songs[at]["song"])
            of_lead, of_backing = self.held(at)
            self.assertTrue(
                torch.allclose(one.stems[LEAD] - of_lead, two.stems[LEAD], atol=1e-06)
            )
            self.assertTrue(
                torch.allclose(
                    one.stems[BAND] + of_lead + of_backing, two.stems[BAND], atol=1e-06
                )
            )
            self.assertGreater(float(of_lead.abs().max()), 0.002)
            self.assertIsNone(two.noise)
            self.assertEqual(one.notes, two.notes)

    def test_the_noise_moves_with_the_voice_it_came_from(self) -> None:
        before, after = (self.examples(), self.examples(self.noises))
        places, still = (
            set(),
            [
                self.examples(self.noises).plain(at).stems[BAND]
                for at in range(len(self.songs))
            ],
        )
        for seed in range(12):
            at = seed % len(self.songs)
            one, two = (
                each.plain(at, np.random.default_rng(seed), 0.5, 0.25)
                for each in (before, after)
            )
            self.assertEqual(one.notes, two.notes)
            self.assertLess(
                float((one.stems.sum(0) - two.stems.sum(0)).abs().max()), 1 / FULL
            )
            self.assertGreater(
                float((one.stems[LEAD] - two.stems[LEAD]).abs().max()), 0.002
            )
            if one.notes:
                self.assertFalse(torch.equal(two.stems[BAND], still[at]))
            places |= {
                (name, place) for name, place in one.notes.get("placed", {}).items()
            }
        self.assertGreater(len(places), 4)

    def test_a_drawn_song_keeps_its_noise_in_the_band(self) -> None:
        before, after = (self.examples(), self.examples(self.noises))
        seen = set()
        for seed in range(16):
            one, two = (
                each.draw(np.random.default_rng(seed)) for each in (before, after)
            )
            self.assertEqual((one.song, one.notes), (two.song, two.notes))
            self.assertTrue(
                torch.allclose(
                    one.stems.sum(0),
                    two.stems.sum(0),
                    atol=0.0003 if one.song == "no band" else 1e-05,
                ),
                one.song,
            )
            self.assertGreater(
                float((two.stems[BAND] - one.stems[BAND]).abs().max()), 0.002
            )
            self.assertIsNone(two.noise)
            seen.add(one.song)
        self.assertEqual(seen, {song["song"] for song in self.songs})

    def test_changes_are_the_same_with_and_without_a_list(self) -> None:
        wild = {
            "varispeed": 2.0,
            "voices_db": 4.0,
            "other_voices_db": (-3.0, 1.5),
            "leave_out": 0.3,
            "other_band": 0.4,
            "placed": 0.5,
            "narrow_band": 0.25,
        }
        before, after = (self.examples(**wild), self.examples(self.noises, **wild))
        for seed in range(6):
            one, two = (
                each.draw(np.random.default_rng(seed)) for each in (before, after)
            )
            self.assertEqual(
                (one.song, one.notes, one.stems.shape),
                (two.song, two.notes, two.stems.shape),
            )

    def test_a_noise_of_another_voice_is_refused(self) -> None:
        wrong = {
            "plain": {"dry_lead": {**self.noises["plain"]["dry_lead"], "of": "another"}}
        }
        self.assertRaises(ValueError, self.examples, wrong)
        self.assertRaises(ValueError, self.examples, self.noises, tuned=0.5)

    def test_the_windows_can_be_those_of_another_list(self) -> None:
        cleaned = copy.deepcopy(self.songs[0])
        wave = sf.read(self.root / cleaned["stems"]["backing"]["file"])[0]
        wave[2 * RATE :] = 0
        sf.write(self.root / "short.flac", wave, RATE, subtype="PCM_24")
        cleaned["stems"]["backing"] |= {
            "file": "short.flac",
            "sha256": hashlib.sha256(
                (self.root / "short.flac").read_bytes()
            ).hexdigest(),
        }
        listed = self.root / "before.json"
        listed.write_text(json.dumps(self.songs), encoding="utf-8")
        plan = train.Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1)
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean(),
            config=types.SimpleNamespace(window=4 * RATE),
        )
        starts = []
        with (
            unittest.mock.patch.object(train, "DATA", self.root),
            unittest.mock.patch.object(train, "DECODED", None),
        ):
            for song, windows in (
                (self.songs[0], {}),
                (cleaned, {}),
                (cleaned, train.pinned_list(listed)),
            ):
                pool = train.Pool(
                    Examples([song], self.root, CALM, torch.device("cpu")),
                    model,
                    replace(plan, windows=windows),
                )
                pool.fill(0)
                starts.append(
                    torch.cat([pool.batch(step)[2] for step in range(20)]).tolist()
                )
            self.assertRaises(
                SystemExit,
                train.windows_of,
                replace(plan, plain=False, windows=windows),
                [],
                torch.device("cpu"),
            )
        self.assertEqual(starts[0], starts[2])
        self.assertNotEqual(starts[0], starts[1])

    def test_no_window_touches_a_skipped_place(self) -> None:
        window, places = (4 * RATE, [[2.0, 6.0], [11.5, 12.0]])
        song = {**self.songs[0], "skipped": places}
        for near in ({}, {"backing": 1.0}):
            free, beside = (
                Examples(
                    [one], self.root, replace(CALM, near=near), torch.device("cpu")
                )
                for one in (self.songs[0], song)
            )
            draws = [np.random.default_rng(3) for _ in range(2)]
            starts = [
                beside.window_start(beside.plain(0), window, draws[0])
                for _ in range(40)
            ]
            self.assertTrue(
                all(
                    (
                        start + window <= first * RATE or start >= end * RATE
                        for start in starts
                        for first, end in places
                    )
                )
            )
            self.assertGreater(len(set(starts)), 20)
            example = free.plain(0)
            self.assertEqual(
                [free.window_start(example, window, draws[1]) for _ in range(9)],
                [
                    free.any_start(example, window, draw)
                    for draw in [np.random.default_rng(3)]
                    for _ in range(9)
                ],
            )
        example = beside.plain(0)
        example.skipped = [(3 * RATE, 17 * RATE)]
        self.assertRaises(
            ValueError, beside.window_start, example, window, np.random.default_rng(0)
        )
        example.skipped = [(4 * RATE, 20 * RATE)]
        self.assertEqual(
            beside.window_start(example, window, np.random.default_rng(0)), 0
        )

    def test_a_plan_pins_its_list(self) -> None:
        path = self.root / "noises.json"
        path.write_text(json.dumps(self.noises), encoding="utf-8")
        plan = train.Plan(
            1, [], True, 8, 1, 1, 1, 0.0001, 1, 1, 1, noises=train.pinned_list(path)
        )
        self.assertEqual(train.read_pinned_list(plan.noises), self.noises)
        path.write_text("{}", encoding="utf-8")
        self.assertRaises(SystemExit, train.read_pinned_list, plan.noises)
        self.assertIsNone(train.read_pinned_list({}))
        self.assertEqual(train.pinned_list(None), {})


if __name__ == "__main__":
    unittest.main()
