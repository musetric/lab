import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from musetric_toolkit.stem_review.listening.catalog import mentions, records
from musetric_toolkit.stem_review.listening.library import read_plans, render
from musetric_toolkit.stem_review.listening.main_cli import (
    AnswerBook,
    AnswerConflictError,
    RangeNotSatisfiableError,
    Site,
    byte_range,
)
from musetric_toolkit.stem_review.listening.pages import PAGES, WEB
from musetric_toolkit.stem_review.listening.queue import merge, new_ids


class TestListening(unittest.TestCase):
    def test_profiles(self) -> None:
        for profile, files in PAGES.items():
            self.assertIn("index.html", files)
            for name, relative in files.items():
                with self.subTest(profile=profile, name=name):
                    text = (WEB / relative).read_text(encoding="utf-8")
                    for dep in re.findall(r"""from ['"]\./([\w.-]+\.js)['"]""", text):
                        self.assertIn(dep, files)

    def test_range(self) -> None:
        self.assertEqual(byte_range("bytes=1-3", 5), (1, 3))
        self.assertEqual(byte_range("bytes=3-", 5), (3, 4))
        self.assertEqual(byte_range("bytes=-3", 5), (2, 4))
        with self.assertRaises(RangeNotSatisfiableError):
            byte_range("bytes=5-", 5)

    def test_private_files_are_not_media(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "clips").mkdir()
            (root / "answers.json").touch()
            path = root / "clips" / "manifest.json"
            path.touch()
            site = Site("queue", root / "painter.js", {"sample": root})
            for name in (
                "answers.json",
                "clips/../answers.json",
                "sample/answers.json",
            ):
                self.assertIsNone(site.media(root, name))
            self.assertEqual(site.media(root, "sample/clips/manifest.json"), path)
            self.assertIsNone(site.asset("../answers.json"))

    def test_revisions(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "answers.json"
            book = AnswerBook(path)
            edit = {"sample.0": "1:01.50", "sample.1": "keep"}
            book.replace(0, edit)
            self.assertIsNone(book.replace(1, edit)[1])
            with self.assertRaises(AnswerConflictError):
                book.replace(0, {})
            before = book.log_path.read_bytes()
            with (
                patch.object(book, "write", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                book.replace(1, {})
            self.assertEqual(book.log_path.read_bytes(), before)
            self.assertEqual(AnswerBook(path).answers, edit)
            other = AnswerBook(path)
            book.replace(1, {"sample.0": "updated"})
            with self.assertRaises(AnswerConflictError):
                other.replace(1, {})
            self.assertEqual(json.loads(path.read_bytes())["revision"], 2)
            question = {"id": "sample", "parts": [{"kind": "text"}]}
            item = {"id": "target", "questions": [question]}
            rows = list(records({"items": [item]}, AnswerBook(path)))
            self.assertEqual(rows[0]["binding"]["item"], "target")
            self.assertEqual(rows[1]["change"]["set"], edit)
            self.assertEqual(rows[2]["change"]["removed"], ["sample.1"])

    def test_mentions(self) -> None:
        items = list(
            mentions("1:02,5 to 1:03.125 and 1:02,5 then 0:09 until 0:12", ("until",))
        )
        self.assertEqual([m["start_s"] for m in items], [62.5, 62.5, 9])
        self.assertEqual([m["end_s"] for m in items], [63.125, None, 12])
        self.assertEqual(list(mentions("1:88")), [])

    def test_merge_protects_existing_ids(self) -> None:
        names = ["1/test", "2/test", "3/extra"]
        self.assertEqual(
            new_ids(names),
            {"1/test": "test-r1", "2/test": "test-r2", "3/extra": "extra"},
        )
        with self.assertRaises(ValueError):
            merge(
                {"groups": [{"items": ["1/test", "1/test"]}]},
                {},
                {1: {"spectrogram": {}}},
            )

    def test_library_keeps_edits_and_escapes_input(self) -> None:
        with TemporaryDirectory() as folder:
            base = Path(folder)
            plan = {
                "answers": str(base / "answers.json"),
                "page": "queue",
                "port": 0,
                "meta": str(base / "meta.json"),
            }
            config = base / "rounds.json"
            config.write_text(json.dumps({"test": plan}), encoding="utf-8")
            item = {
                "id": "sample",
                "type": "set",
                "parts": [],
                "questions": [{"id": "m", "parts": [{"kind": "text"}]}],
            }
            Path(plan["meta"]).write_text(
                json.dumps({"items": [item]}), encoding="utf-8"
            )
            book = AnswerBook(Path(plan["answers"]))
            book.replace(0, {"m.0": "<first>"})
            book.replace(1, {})
            body = render(read_plans(config))
            self.assertIn(b"&lt;first&gt;", body)
            self.assertIn(b"removed", body)
            self.assertIn(b"/open/test#sample", body)
            config.write_text(
                json.dumps({"first": plan, "other": dict(plan, port=1)}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_plans(config)
