import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.listening.builder.results import RoundBook, export
from musetric_toolkit.stem_review.listening.builder.rounds import (
    build,
    prepare,
    read,
    verify,
    write,
)
from musetric_toolkit.stem_review.listening.builder.templates import TEMPLATES, example
from musetric_toolkit.stem_review.listening.library import read_plans, render
from musetric_toolkit.stem_review.listening.main_cli import AnswerConflictError


class TestBuilder(unittest.TestCase):
    def setUp(self) -> None:
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.audio = self.root / "a.wav"
        self.other = self.root / "b.wav"
        self.plan = self.root / "plan.json"
        self.dest = self.root / "round"
        samples = np.zeros((8000, 2))
        samples[500:700, 0] = 0.75
        for file, signal in ((self.audio, samples), (self.other, -samples)):
            sf.write(file, signal, 16000, subtype="PCM_24")

    def test_starters(self) -> None:
        for name in TEMPLATES:
            plan = self.root / (name + ".json")
            example(name, plan, [] if name == "cards" else [self.audio, self.other])
            meta = prepare(plan)
            self.assertTrue(meta["items"][0]["questions"])
            with self.assertRaises(FileExistsError):
                example(name, plan, [])

    def test_sources_and_versions(self) -> None:
        example("quality", self.plan, [self.audio, self.other, self.audio])
        meta = build(self.plan, self.dest)
        item = meta["items"][0]
        self.assertEqual(item["questions"][0]["id"], "item-1.verdict.track-2")
        self.assertEqual(len(item["ways"]), 2)
        manifest = read(self.dest / "clips/manifest.json")
        tracks = manifest["items"]["item-1"]["tracks"]
        data = [sf.read(self.dest / t["src"])[0] for t in tracks]
        self.assertEqual(data[2].max(), 1.5)
        for i in (1, 3):
            np.testing.assert_array_equal(data[i] + data[i + 1], data[0])
        with self.assertRaises(FileExistsError):
            build(self.plan, self.dest)
        self.assertEqual(verify(self.dest), meta)
        (self.dest / tracks[0]["src"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify(self.dest)

    def test_typed_history(self) -> None:
        write(
            self.plan,
            dict(
                title="Test",
                forms=TEMPLATES,
                items=[
                    dict(
                        id="a",
                        tracks={"left": "a.wav"},
                        start_frame=100,
                        end_frame=1400,
                        origin_frame=2000,
                        forms=["noise", "compare"],
                    ),
                    dict(id="b", context="Description", forms=["cards"]),
                ],
            ),
        )
        meta = build(self.plan, self.dest)
        book = RoundBook(self.dest, meta)
        point = dict(
            id="first",
            layers=["left"],
            start=2100,
            end=None,
            label="Click",
            note="Onset",
        )
        region = dict(point, id="second", end=3400)
        answers = {
            "a.sounds": json.dumps([point, region]),
            "a.action": "Clean",
            "a.pick": "A",
            "a.confidence": "4",
            "a.timing": "-1.2",
            "a.action.note": "Two events",
        }
        book.replace(0, answers)
        with self.assertRaises(AnswerConflictError):
            book.replace(0, {})
        for bad in [
            {"a.action": "bad"},
            {"unknown": "x"},
            {"a.confidence": "6"},
            {"a.timing": "nan"},
            {"a.sounds": json.dumps([dict(region, end=3401)])},
            {"a.sounds": json.dumps([point, point])},
        ]:
            with self.assertRaises(ValueError):
                book.replace(1, bad)
        self.assertEqual(RoundBook(self.dest, meta).answers, answers)
        output = self.root / "labels.jsonl"
        export(self.dest, output)
        a, b = map(json.loads, output.read_bytes().splitlines())
        self.assertTrue(a["complete"])
        self.assertFalse(b["complete"])
        self.assertEqual(a["answers"][0]["value"], [point, region])
        self.assertEqual(a["answers"][1]["comment"], "Two events")
        self.assertEqual(a["answers"][3]["value"], 4)
        self.assertEqual(a["answers"][4]["value"], -1.2)
        self.assertEqual(a["window"]["start"], 2100)
        index = self.root / "library.json"
        write(index, {"round": dict(page="builder", data=str(self.dest), port=8765)})
        self.assertIn(b"/open/round#a", render(read_plans(index)))
        self.assertEqual(len(book.log_path.read_bytes().splitlines()), 1)

    def test_comments_with_independent_markers(self) -> None:
        example("quality", self.plan, [self.audio, self.other])
        meta = build(self.plan, self.dest)
        book = RoundBook(self.dest, meta)
        item = meta["items"][0]
        original, candidate, removed = [p["file"] for p in item["parts"]]
        question = item["questions"][0]["id"]
        view = dict(start=200, end=7200, low_hz=50, high_hz=6000)
        point = dict(start=400, cursor=400, end=None, view=view)
        loop = dict(start=800, cursor=2000, end=2400, view=view)
        mix = dict(
            mode="difference",
            version=candidate,
            enabled=[candidate],
            solo=[removed],
            layers=[removed],
            loudness_db=6,
            lift=True,
        )
        markers = [
            dict(time=point, mix=None, tab=None),
            dict(time=None, mix=mix, tab=None),
            dict(time=loop, mix=mix, tab=None),
        ]
        general = dict(
            id="whole", text="Track note", labels=[], question=None, markers=[]
        )
        first = dict(
            general,
            id="first",
            question=question,
            text="Lip movements",
            labels=["Mouth"],
            markers=markers,
        )
        second = dict(general, id="second", question=question, text="Keep this breath")
        notes = [general, first, second]
        key = "comments:" + item["id"]
        answers = {key: json.dumps(notes)}
        book.replace(0, answers)
        self.assertEqual(RoundBook(self.dest, meta).answers, answers)
        out = self.root / "labels.jsonl"
        export(self.dest, out)
        record = read(out)
        self.assertEqual(record["comments"], notes)
        index = self.root / "library.json"
        write(index, {"round": dict(page="builder", data=str(self.dest), port=8765)})
        page = render(read_plans(index))
        self.assertIn(b"Lip movements", page)
        self.assertIn(b"0.025 s", page)
        self.assertIn(b"/open/round#item-1", page)
        self.assertFalse(record["complete"])
        self.assertIn(question, record["missing"])
        self.assertIsNone(record["answers"][0]["comment"])
        for invalid in [
            [first, first],
            [dict(first, question="wrong")],
            [dict(general, text="")],
            [dict(first, labels=[None])],
        ]:
            with self.assertRaises(ValueError):
                book.replace(1, {key: json.dumps(invalid)})
        for invalid_marker in [
            dict(time=None, mix=None, tab=None),
            dict(markers[0], time=dict(point, cursor=300)),
            dict(markers[0], time=dict(loop, end=8001)),
            dict(markers[0], time=dict(loop, end=810, cursor=800)),
            dict(markers[0], time=dict(loop, view=dict(view, high_hz=0))),
            dict(markers[1], mix=dict(mix, layers=[original])),
            dict(markers[1], mix=dict(mix, version=removed)),
            dict(markers[1], mix=dict(mix, solo=["bad"])),
            dict(markers[2], tab="wrong"),
        ]:
            bad = dict(first, markers=[invalid_marker])
            with self.assertRaises(ValueError):
                book.replace(1, {key: json.dumps([bad])})
        self.assertEqual(book.answers, answers)
        self.assertEqual(book.revision, 1)
        book.replace(1, answers | {question: "Keep"})
        export(self.dest, self.root / "next.jsonl")
        self.assertTrue(read(self.root / "next.jsonl")["complete"])

    def test_no_events_is_explicit(self) -> None:
        example("noise", self.plan, [self.audio])
        meta = build(self.plan, self.dest)
        book = RoundBook(self.dest, meta)
        book.replace(0, {"item-1.sounds": "[]", "item-1.action": "Keep"})
        other = self.root / "other"
        example("cards", self.root / "cards.json", [])
        second = build(self.root / "cards.json", other)
        (other / "answers.json").write_bytes(book.path.read_bytes())
        with self.assertRaises(ValueError):
            RoundBook(other, second)

    def test_plan_errors(self) -> None:
        bad = dict(id="a", forms=["roles"], tracks={"voice": "a.wav"})
        for i, changes in enumerate(
            [
                dict(id="../a"),
                dict(forms=["roles", "roles"]),
                dict(forms=["missing"]),
                dict(end_frame=8500),
                dict(mode="difference"),
                dict(start_frame=-1),
                dict(tracks={"voice": {"path": "a.wav", "sha256": "wrong"}}),
                dict(fields=[dict(kind="text", label="Tag", id="tag", at=[1])]),
                dict(fields=[dict(kind="text", label="Tag", id="tag", track="wrong")]),
                dict(tracks={"voice": "a.wav", "Voice": "b.wav"}),
                dict(typo=True),
            ]
        ):
            plan = self.root / f"test-{i}.json"
            write(plan, dict(title="Test", forms=TEMPLATES, items=[bad | changes]))
            with self.assertRaises(ValueError):
                build(plan, self.dest)
            self.assertFalse(self.dest.exists())

    def test_full_collection_is_explicit(self) -> None:
        items = [
            dict(id=f"card-{n}", forms=["cards"], context="example") for n in range(21)
        ]
        write(self.plan, dict(title="Test", forms=TEMPLATES, items=items))
        with self.assertRaisesRegex(ValueError, "--all"):
            build(self.plan, self.dest)
        self.assertEqual(
            len(build(self.plan, self.dest, full=True)["items"]), len(items)
        )
