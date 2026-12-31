from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT, RATE = Path(__file__).resolve().parents[2], 44100
SILENT_DB = -100
TIDE, SYNTH, VOICE = ("a" * 64, "b" * 64, "c" * 64)
PLAN = {
    "steps": 7000,
    "songs": [],
    "plain": True,
    "width": 64,
    "heads": 8,
    "batch": 4,
    "pool": 6,
    "rate": 3e-4,
    "warmup": 100,
    "seed": 1,
    "kept_every": 7000,
}
RULE = "Every synthesiser may be learned from."
LISTS = {
    "owners_words.json": {
        "words": [
            {
                "song": "synth",
                "track": "pad",
                "sound": SYNTH,
                "page": "round-1",
                "question": "synth.rule",
                "answer": "synthesised, by the owner's rule of 2026-12-30",
                "shown_by": "the page of the recording names the synthesiser",
                "beside_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
            }
        ]
    },
    "accepted_cuts.json": {
        "versions": [{"commit": "abc1234", "not heard by the owner": "looked at"}]
    },
    "recorded_noises.json": [
        {
            "file": "assets/noises/tide.wav",
            "sha256": "",
            "half": "learning",
            "sort": "steady",
            "kind": "water",
            "place": [0.0, 4.0],
        }
    ],
    "licensed_recordings.json": [
        {
            "sha256": TIDE,
            "person": "Maker Of Tides",
            "licence": "CC BY 4.0",
            "page": "https://example.org/tide",
        }
    ],
    "held_seconds.settings.json": {
        "over the quarter": {"a01.dry_lead": "stays", "a02.dry_lead": "goes"}
    },
    "songs.json": [{"song": "a01", "heard": {"voices": ["Free One"], "band": []}}],
    "noise_sides.json": {
        "listened to, never learned from or tested with": [],
        "headphones not known, and yet clean sound in the noise lesson alone": [],
        "fills at most this share of the examples with a voice": {},
    },
    "outlook.json": {"recordings": []},
    "second_guard.json": [],
    "held_seconds.json": [],
    "never_clean.json": [],
    "never_noise.json": [],
}
AUTHORS = [
    {"author": "Free One", "state": "read and nothing found", "pages": []},
    {"author": "Held One", "state": "held", "pages": []},
    {"author": "Shut One", "state": "forbids", "pages": []},
]


def answer_of(ask) -> str:
    try:
        return json.dumps(ask())
    except SystemExit as refused:
        return f"refused: {refused}"
    except Exception as broken:
        return f"broken: {type(broken).__name__}: {broken}"


def noise_by(person: str, sha256: str) -> dict:
    return {"noise": person, "person": person, "sha256": sha256, "half": "learning"}


def tell() -> None:
    import torch  # noqa: PLC0415

    from musetric_toolkit.stem_sources.fetch import authors  # noqa: PLC0415
    from musetric_toolkit.stem_training import (  # noqa: PLC0415
        held_seconds,
        licensed,
        manifest,
        noise_lesson,
        own_noise,
        recorded_noises,
        review,
        train,
        train_loudness,
    )

    def fault(row: dict, sound: str) -> str:
        return review.fault_of(row, [sound], True)

    def rooms(**told: float) -> int:
        plan = train.plan_from({**PLAN, **told})
        return len(train.rooms_of(plan, train.replace(train.Recipe(), **plan.recipe)))

    def shut(plan: dict, name: str) -> list[str]:
        return train.People(train.plan_from(plan)).against([name])

    def held(voice: str) -> str:
        wave = torch.ones(2, 10 * RATE)
        return held_seconds.too_much_held(wave, [[0.0, 5.0]], voice)

    def learned(person: str, sha256: str) -> int:
        return len(train_loudness.learning_rows([], [noise_by(person, sha256)]))

    def registered(**other: str) -> int:
        known = {
            authors.plain(entry["author"]): entry
            for entry in authors.load(manifest.AUTHORS_FILE)
        }
        rows = [{**LISTS["licensed_recordings.json"][0], **other}]
        return len(licensed.checked(rows, known))

    noises = recorded_noises.recorded_noises("learning")
    pad = torch.zeros(1, 8 * RATE)
    pad[:, : 4 * RATE] = 0.1 * torch.randn(1, 4 * RATE)
    rule = (
        "none, by the owner's rule on synthesisers; what its file holds in the rests"
        " stands for it"
    )
    asked = {
        "synthesiser": lambda: fault(
            {"heard": review.read(review.WORDS)["words"]}, SYNTH
        ),
        "unheard cut": lambda: fault({"cut_by": "abc1234"}, VOICE),
        "own noise": lambda: max(own_noise.own_noise(pad, rule).db) < SILENT_DB,
        "noise": lambda: list(recorded_noises.read_noise(noises[0]).shape),
        "take": lambda: noise_lesson.path_of(noises[0]).is_file(),
        "no such noise": lambda: str(noise_lesson.path_of({"file": "assets/none"})),
        "licensed": lambda: learned("Maker Of Tides", TIDE),
        "another recording": lambda: learned("Maker Of Tides", VOICE),
        "nobody knows": lambda: learned("Somebody", VOICE),
        "forbids": lambda: learned("Shut One", TIDE),
        "registered": registered,
        "registered, forbids": lambda: registered(person="Shut One"),
        "registered, not open": lambda: registered(licence="CC BY-NC 4.0"),
        "no room is laid": rooms,
        "an effect is laid": lambda: rooms(effects=0.5),
        "the songs are changed": lambda: rooms(plain=False),
        "nothing is laid on the changed songs": lambda: rooms(
            plain=False, recipe={"effect": 0.0}
        ),
        "stays": lambda: held("a01.dry_lead"),
        "goes": lambda: held("a02.dry_lead"),
        "nobody said": lambda: held("a03.dry_lead"),
        "old short plan": lambda: shut(PLAN, "Held One"),
        "old long plan": lambda: shut({**PLAN, "steps": 20_000}, "Held One"),
        "new plan": lambda: shut({**PLAN, "held_authors": "never"}, "Held One"),
        "old plan, forbids": lambda: shut(PLAN, "Shut One"),
    }
    sys.stdout.write(json.dumps({name: answer_of(ask) for name, ask in asked.items()}))


def written(path: Path, told: dict | list | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        told if isinstance(told, str) else json.dumps(told), encoding="utf-8"
    )


class ListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        project, data, workspace = (
            folder / name for name in ("project", "data", "workspace")
        )
        tide = workspace / "assets" / "noises" / "tide.wav"
        tide.parent.mkdir(parents=True)
        dice = np.random.default_rng(0)
        sf.write(tide, 0.01 * dice.standard_normal((4 * RATE, 2)), RATE)
        pinned = hashlib.sha256(tide.read_bytes()).hexdigest()
        rows = [{**LISTS["recorded_noises.json"][0], "sha256": pinned}]
        for name, told in {**LISTS, "recorded_noises.json": rows}.items():
            written(project / "tools" / "train" / name, told)
        written(project / "tools" / "fetch" / "authors.json", AUTHORS)
        written(data / "round-1" / "answers.json", {"answers": {"synth.rule": RULE}})
        looks = [
            {"sound": VOICE, "by": by, "commit": "abc1234", "verdict": "good"}
            for by in ("coordinator", "critic")
        ]
        written(
            data / "first-training" / "cleaner" / "songs-1" / "looked-at.jsonl",
            "".join(json.dumps(look) + "\n" for look in looks),
        )
        told = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-P",
                "-X",
                "utf8",
                "-c",
                f"from {__name__} import tell; tell()",
            ],
            env={
                **{
                    name: value
                    for name, value in os.environ.items()
                    if not name.startswith("MUSETRIC_STEM")
                },
                "PYTHONPATH": str(ROOT),
                "CUDA_VISIBLE_DEVICES": "-1",
                "MUSETRIC_STEM_PROJECT": str(project),
                "MUSETRIC_STEM_AUDIO": str(data),
                "MUSETRIC_STEM_WORKSPACE": str(workspace),
            },
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        if told.returncode:
            raise AssertionError(told.stderr)
        cls.told = json.loads(told.stdout.splitlines()[-1])

    def let_in(self, *names: str) -> None:
        for name in names:
            with self.subTest(name):
                self.assertNotRegex(self.told[name], "^(refused|broken)")

    def refused(self, name: str, *words: str) -> None:
        with self.subTest(name):
            self.assertTrue(self.told[name].startswith("refused"), self.told[name])
            for word in words:
                self.assertIn(word, self.told[name])

    def test_the_words_of_the_lists_are_the_words_of_the_code(self) -> None:
        for name in ("synthesiser", "unheard cut"):
            self.assertEqual((name, self.told[name]), (name, '""'))
        self.assertEqual(self.told["own noise"], "true")

    def test_noises_are_found_from_the_root_of_the_workspace(self) -> None:
        self.let_in("noise", "take")
        self.assertEqual(self.told["take"], "true")
        self.refused("no such noise", "MUSETRIC_STEM_WORKSPACE")

    def test_an_open_licence_lets_in_that_recording_and_nobody_else(self) -> None:
        self.let_in("licensed")
        self.refused("another recording", "maker of tides", "licensed_recordings.json")
        self.refused("nobody knows", "somebody")
        self.refused("forbids", "shut one")

    def test_no_licence_lets_in_who_forbids_it_and_a_closed_one_nobody(self) -> None:
        self.let_in("registered")
        self.refused("registered, forbids", "shut one does not allow it")
        self.refused("registered, not open", "CC BY-NC 4.0")

    def test_a_voice_held_over_a_quarter_goes_the_way_the_list_says(self) -> None:
        self.assertEqual(self.told["stays"], '""')
        self.assertIn("50% of its singing is held", self.told["goes"])
        self.refused("nobody said", "a03.dry_lead", "held_seconds.settings.json")

    def test_the_list_of_rooms_is_asked_for_where_a_room_is_laid(self) -> None:
        self.let_in("no room is laid", "nothing is laid on the changed songs")
        for name in ("an effect is laid", "the songs are changed"):
            self.refused(name, "recorded_rooms.json is missing")

    def test_a_plan_is_read_with_the_rule_for_held_authors_it_was_made_by(self) -> None:
        self.assertEqual(self.told["old short plan"], "[]")
        for name in ("old long plan", "new plan"):
            self.assertEqual((name, self.told[name]), (name, '["Held One (held)"]'))
        self.assertEqual(self.told["old plan, forbids"], '["Shut One (forbids)"]')
