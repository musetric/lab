from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from musetric_toolkit.stem_training import start_run
from musetric_toolkit.stem_training.start_run import (
    LOCK,
    OUTPUT,
    held,
    is_running,
    start,
)

LONG_S = 60


class StartTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.run_folder = Path(self.enterContext(folder)) / "run"

    def ended(self) -> None:
        until = time.monotonic() + LONG_S
        while is_running(self.run_folder) and time.monotonic() < until:
            time.sleep(0.1)

    def test_a_program_runs_apart_and_what_it_says_is_kept(self) -> None:
        self.run_folder.mkdir()
        given = self.run_folder / "given.json"
        given.write_text(json.dumps({"a": 1}), encoding="utf-8")
        start(self.run_folder, "json.tool", [str(given), "--compact"])
        self.ended()
        start(self.run_folder, "json.tool", [str(given), "--compact"])
        self.ended()
        said = (self.run_folder / OUTPUT).read_text(encoding="utf-8")
        self.assertEqual(said.split(), ['{"a":1}'] * 2)

    def test_a_second_start_is_refused_while_the_first_lives(self) -> None:
        self.run_folder.mkdir()
        with (self.run_folder / LOCK).open("a+b") as file:
            self.assertTrue(held(file))
            with (
                mock.patch.object(start_run, "detached") as begun,
                self.assertRaisesRegex(SystemExit, "running already"),
            ):
                start(self.run_folder, "json.tool", [])
            begun.assert_not_called()
        self.assertFalse(is_running(self.run_folder))

    def test_a_program_that_fails_at_once_says_where_to_look(self) -> None:
        with self.assertRaisesRegex(SystemExit, OUTPUT):
            start(self.run_folder, "json.tool", ["no-such-file.json"])
        with self.assertRaisesRegex(SystemExit, "there is no module"):
            start(self.run_folder, "no_such_program", [])
