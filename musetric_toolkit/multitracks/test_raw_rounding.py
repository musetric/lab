from __future__ import annotations

import argparse
import base64
import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import pcm_hash
from musetric_toolkit.denoise_audio.parameters import SCALE
from musetric_toolkit.multitracks import raw, raw_rounding


def _pack(codes: list[int]) -> str:
    wire = np.asarray(codes, dtype="<u4").tobytes()
    return base64.b64encode(zlib.compress(wire)).decode("ascii")


class RoundingTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.track = "t0001"
        self.path = self.root / "metadata/rounding/t0001.json"
        self.path.parent.mkdir(parents=True)
        self.audio = np.arange(100).reshape(50, 2) / SCALE
        self.taken = np.zeros_like(self.audio)
        self.correction = np.zeros_like(self.audio)
        self.correction[0, 0] = 2 / SCALE
        self.correction[-1, 1] = -4 / SCALE
        self.reference = dict(
            format=raw_rounding.CODEC,
            above_four_lsb=0,
            path=self.path.relative_to(self.root).as_posix(),
            count=2,
            max_abs_lsb=4,
            observed_cleaned_pcm_sha256=pcm_hash(self.audio),
            observed_taken_pcm_sha256=pcm_hash(self.taken),
        )
        self.spec = dict(
            track=self.track,
            archive_sha256="archive",
            raw_role_pcm_s32le_sha256=pcm_hash(self.audio),
            monitor_flac_sha256=None,
            filter_input_pcm_s32le_sha256=pcm_hash(self.audio),
            requires_monitor_subtraction=False,
            sample_rate=44100,
            frames=50,
            channels=2,
            profile_id="fixture",
            filter_settings={"profile": "fixture"},
            rounding=self.reference,
            layers_before_manual=dict(
                cleaned=dict(pcm_s32le_sha256=pcm_hash(self.audio - self.correction)),
                taken=dict(pcm_s32le_sha256=pcm_hash(self.correction)),
            ),
        )
        self.row = dict(id=self.track, raw_rebuild=self.spec)
        self.entry = raw_rounding._bindings(self.spec)
        self.entry["encoded"] = _pack([11, 798])
        self.write_table()

    def write_table(self) -> None:
        data = json.dumps(self.entry).encode("utf8")
        self.reference["sha256"] = hashlib.sha256(data).hexdigest()
        self.path.write_bytes(data)

    def test_exact_bounded_pair(self) -> None:
        table = raw_rounding.Rounding.load(self.root, self.row)
        voice, noise = table.apply(self.audio, self.audio, self.taken)
        np.testing.assert_array_equal(voice, self.audio - self.correction)
        np.testing.assert_array_equal(noise, self.correction)
        np.testing.assert_array_equal(voice + noise, self.audio)
        self.assertFalse(self.taken.any())

    def test_reject_wrong_input_and_output(self) -> None:
        table = raw_rounding.Rounding.load(self.root, self.row)
        with self.assertRaisesRegex(ValueError, "pre-rounding cleaned"):
            table.apply(self.audio, self.audio - self.correction, self.taken)
        with self.assertRaisesRegex(ValueError, "pre-rounding taken"):
            table.apply(self.audio, self.audio, self.correction)
        with self.assertRaisesRegex(ValueError, "pre-rounding input"):
            table.apply(self.audio - self.correction, self.audio, self.taken)
        self.entry["encoded"] = _pack([10, 798])
        self.write_table()
        with self.assertRaisesRegex(ValueError, "corrected"):
            raw_rounding.Rounding.load(self.root, self.row).apply(
                self.audio, self.audio, self.taken
            )

    def test_wrong_recipe_or_table(self) -> None:
        self.spec["filter_settings"]["profile"] = "other"
        with self.assertRaisesRegex(ValueError, "recipe"):
            raw_rounding.Rounding.load(self.root, self.row)
        self.path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            raw_rounding.Rounding.load(self.root, self.row)
        self.reference["path"] = "../other.json"
        with self.assertRaisesRegex(ValueError, "path"):
            raw_rounding.Rounding.load(self.root, self.row)

    def test_stream_bounds(self) -> None:
        for codes in ([11, 0], [11, 806], [11], [11, 798, 10]):
            self.entry["encoded"] = _pack(codes)
            self.write_table()
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                raw_rounding.Rounding.load(self.root, self.row)
        for count, samples in [(0, 100), (3, 100), (500001, 30000000)]:
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "count"):
                raw_rounding._positions("", count, samples, raw_rounding.CODEC)

    def test_extended_size_and_fraction(self) -> None:
        codec = raw_rounding.EXTENDED_CODEC
        positions, units = raw_rounding._positions(_pack([31, 16]), 2, 100000, codec)
        np.testing.assert_array_equal(positions, [0, 1])
        np.testing.assert_array_equal(units, [8, -1])
        with self.assertRaisesRegex(ValueError, "large computation"):
            raw_rounding._positions(_pack([31, 24]), 2, 100000, codec)
        with self.assertRaisesRegex(ValueError, "large computation"):
            raw_rounding._positions(_pack([31]), 1, 99999, codec)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            raw_rounding._positions(_pack([31]), 1, 100000, "unsupported")

    def test_extended_requires_a_repeat_and_exact_pair(self) -> None:
        audio = np.zeros((50000, 2))
        moved = audio.copy()
        moved[-1, 1] = -6 / SCALE
        self.reference.update(
            format=raw_rounding.EXTENDED_CODEC,
            above_four_lsb=1,
            count=1,
            max_abs_lsb=6,
            observed_cleaned_pcm_sha256=pcm_hash(audio),
            observed_taken_pcm_sha256=pcm_hash(audio),
        )
        self.spec.update(
            frames=len(audio),
            raw_role_pcm_s32le_sha256=pcm_hash(audio),
            filter_input_pcm_s32le_sha256=pcm_hash(audio),
            layers_before_manual=dict(
                cleaned=dict(pcm_s32le_sha256=pcm_hash(-moved)),
                taken=dict(pcm_s32le_sha256=pcm_hash(moved)),
            ),
        )
        self.entry = raw_rounding._bindings(self.spec)
        self.entry["encoded"] = _pack([(100000 << 4) + 10])
        self.write_table()
        with self.assertRaisesRegex(ValueError, "repeated CPU"):
            raw_rounding.Rounding.load(self.root, self.row)
        self.entry.update(
            repeat_source=self.entry["source"], repeat_input_pcm_sha256=pcm_hash(audio)
        )
        self.write_table()
        table = raw_rounding.Rounding.load(self.root, self.row)
        voice, noise = table.apply(audio, audio, audio)
        np.testing.assert_array_equal(noise, moved)
        np.testing.assert_array_equal(voice, -moved)

    def test_reject_trailing_bytes_and_invalid_header(self) -> None:
        wire = base64.b64decode(self.entry["encoded"])
        for data in (wire + b"x", wire[:-1], b"bad data"):
            self.entry["encoded"] = base64.b64encode(data).decode("ascii")
            self.write_table()
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                raw_rounding.Rounding.load(self.root, self.row)

    def test_file_size_limit_precedes_decoding(self) -> None:
        data = b" " * (raw_rounding.MAX_BYTES + 1)
        self.path.write_bytes(data)
        self.reference["sha256"] = hashlib.sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, "Oversized"):
            raw_rounding.Rounding.load(self.root, self.row)

    def test_explicit_opt_in_and_monitor(self) -> None:
        args = argparse.Namespace(
            dataset=self.root, apply_rounding=False, role_only=False, monitor=None
        )
        self.assertIsNone(raw._requested_rounding(args, self.row))
        args.apply_rounding = True
        self.assertIsNotNone(raw._requested_rounding(args, self.row))
        self.spec["requires_monitor_subtraction"] = True
        with self.assertRaisesRegex(ValueError, "archived monitor"):
            raw._requested_rounding(args, self.row)

    def test_reject_non_complementary_layers(self) -> None:
        self.spec["filter_input_pcm_s32le_sha256"] = pcm_hash(self.taken)
        self.entry["input_pcm_sha256"] = pcm_hash(self.taken)
        self.write_table()
        table = raw_rounding.Rounding.load(self.root, self.row)
        with self.assertRaisesRegex(ValueError, "sum"):
            table.apply(self.taken, self.audio, self.taken)
