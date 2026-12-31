import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from musetric_toolkit.stem_sources import locations
from musetric_toolkit.stem_sources.clean import irs, survey
from musetric_toolkit.stem_sources.fetch import gate
from musetric_toolkit.stem_sources.rounds import ccmixter
from musetric_toolkit.stem_sources.sources import table


class TestSources(unittest.TestCase):
    def test_room_catalog_uses_the_audio_root(self) -> None:
        with patch.object(locations, "STEM_AUDIO", Path("somewhere")):
            for prefix in ("", "tmp/separation/from-scratch/"):
                self.assertEqual(
                    locations.room_path(prefix + "cleaner/response.wav"),
                    Path("somewhere/cleaner/response.wav"),
                )
            with self.assertRaises(ValueError):
                locations.room_path("../outside.wav")

    def test_probe_follows_the_selected_binary(self) -> None:
        with (
            patch.object(locations, "FFMPEG", "configured"),
            patch.object(locations, "FFPROBE", "separate"),
        ):
            self.assertEqual(locations.probe_for("configured"), "separate")
            self.assertEqual(locations.probe_for("ffmpeg.exe"), "ffprobe.exe")
            self.assertEqual(locations.probe_for("ffmpeg"), "ffprobe")

    def test_settings_stop_when_asked_and_not_when_imported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(locations, "STEM_PROJECT", Path(folder)):
                settings = locations.catalog("clean", "bank", "the songs")
            for asked in (
                settings.check,
                lambda: settings["motor_sounds"],
                lambda: settings.numbered("song", 1, 2),
            ):
                with self.assertRaisesRegex(
                    SystemExit, r"bank.settings.json is missing. It holds the songs"
                ):
                    asked()
            settings.file.parent.mkdir(parents=True)
            settings.file.write_text(json.dumps({"song_1": "a", "song_2": "b"}))
            settings.check()
            self.assertEqual(settings.numbered("song", 1, 2), ("a", "b"))
            with self.assertRaisesRegex(SystemExit, "lacks motor_sounds"):
                settings.__getitem__("motor_sounds")

    def test_the_gate_answers_for_help_without_its_sites(self) -> None:
        said = io.StringIO()
        with (
            patch.object(sys, "argv", ["gate", "--help"]),
            contextlib.redirect_stdout(said),
            self.assertRaises(SystemExit) as ended,
        ):
            gate.main()
        self.assertEqual(ended.exception.code, 0)
        with self.assertRaisesRegex(SystemExit, r"sites.json is missing"):
            gate.read_sites(Path("nowhere/sites.json"))

    def test_round_references_are_hashable_after_loading(self) -> None:
        first = {"file": "source.zip", "entry": "main.wav"}
        second = {"file": "source.zip", "entry": "double.wav"}
        song = ccmixter.configured_song(
            {
                "item": "unit",
                "title": "Test",
                "parts": [
                    {
                        "name": "vocals",
                        "label": "Vocals",
                        "role": "vocal",
                        "sources": [first, second],
                    }
                ],
                "mixes": [],
                "kept": [],
                "gains": [[first, -1.5]],
                "gain_of": [[second, first]],
                "offsets": [[second, -79, "aligned"]],
            }
        )
        lead, double = song.played()
        self.assertEqual(song.gain_db(double), -1.5)
        self.assertEqual(song.offset(lead), 0)
        self.assertEqual(song.offset(double), -79)

    def test_flat_peaks_in_a_wave(self) -> None:
        wave = np.repeat(np.tile([1.0, -1.0], 100), 16)
        self.assertEqual(table.flat_share(wave), 1)

    def test_short_recording_has_no_measurable_floor(self) -> None:
        wave = np.full((1, survey.SIZE), 0.125, np.float32)
        _, floor, bands, live = survey.floor(wave)
        self.assertIsNone(floor)
        self.assertIsNone(bands)
        self.assertEqual(live, 1)

    def test_response_is_tested_on_the_second_half(self) -> None:
        dry = torch.zeros(4096, dtype=torch.float64)
        dry[0] = dry[len(dry) // 2] = 1
        room = dry.repeat(2, 1)
        estimated = irs.measure(dry, room)
        self.assertAlmostEqual(estimated["explained_second_half"], 1.0, places=5)
        self.assertEqual(estimated["fx_dry_db"], 0)
        room[:, len(dry) // 2 :] *= -1
        self.assertLess(irs.measure(dry, room)["explained_second_half"], 0)
