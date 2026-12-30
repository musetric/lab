from __future__ import annotations

import base64
import hashlib
import json
import re
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from musetric_toolkit.denoise_audio.audio_io import pcm_hash
from musetric_toolkit.denoise_audio.parameters import SCALE

if TYPE_CHECKING:
    from pathlib import Path

MAX_BYTES = 3 * 1024 * 1024
MAX_CHANGES = 500_000
STANDARD_UNITS = 4
MAX_UNITS = 8
SAMPLES_PER_CHANGE = 50
SAMPLES_PER_LARGE_CHANGE = 100_000
CODEC = "zlib_u32le_gap3_abs_minus_one1_sign0"
EXTENDED_CODEC = "zlib_u32le_gap4_abs_minus_one1_sign0"


def _read(dataset: Path, track: str, reference: dict) -> dict:
    if not re.fullmatch(r"t[0-9]+", track):
        raise ValueError("Invalid raw track identifier")
    relative = f"metadata/rounding/{track}.json"
    if reference["path"] != relative:
        raise ValueError("Unexpected rounding table path")
    path = (dataset / relative).resolve(strict=True)
    if not path.is_relative_to(dataset.resolve()) or not path.is_file():
        raise ValueError("Use a local rounding table within the dataset")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("Oversized or mismatched rounding table")
    return json.loads(data)


def _positions(
    payload: str, count: int, samples: int, codec: str
) -> tuple[np.ndarray, np.ndarray]:
    if codec not in (CODEC, EXTENDED_CODEC):
        raise ValueError("Unknown computation adjustment format")
    shift = 4 if codec == EXTENDED_CODEC else 3
    if type(count) is not int or not 0 < count <= min(
        MAX_CHANGES, samples // SAMPLES_PER_CHANGE
    ):
        raise ValueError("Invalid rounding count or changed fraction")
    inflater = zlib.decompressobj()
    length = count * np.dtype("<u4").itemsize
    try:
        raw = inflater.decompress(base64.b64decode(payload, validate=True), length + 1)
    except zlib.error as error:
        raise ValueError("Invalid compressed rounding data") from error
    if len(raw) != length or not inflater.eof or inflater.unused_data:
        raise ValueError("Invalid rounding stream length")
    codes = np.frombuffer(raw, dtype="<u4")
    gaps = codes >> shift
    positions = np.cumsum(gaps, dtype=np.int64) - 1
    if not gaps.all() or positions[-1] >= samples:
        raise ValueError("Repeated or out-of-range rounding position")
    signs = (codes & 1).astype(np.int32) * 2 - 1
    magnitudes = ((codes >> 1) & ((1 << (shift - 1)) - 1)).astype(np.int32) + 1
    large = np.count_nonzero(magnitudes > STANDARD_UNITS)
    if large > samples // SAMPLES_PER_LARGE_CHANGE:
        raise ValueError("Too many large computation differences")
    return positions, magnitudes * signs


def _bindings(spec: dict) -> dict:
    reference = spec["rounding"]
    settings = json.dumps(
        spec["filter_settings"], sort_keys=True, separators=(",", ":")
    )
    return {
        "track": spec["track"],
        "archive_sha256": spec["archive_sha256"],
        "role_pcm_sha256": spec["raw_role_pcm_s32le_sha256"],
        "monitor_sha256": spec["monitor_flac_sha256"],
        "input_pcm_sha256": spec["filter_input_pcm_s32le_sha256"],
        "sample_rate": spec["sample_rate"],
        "frames": spec["frames"],
        "channels": spec["channels"],
        "profile": spec["profile_id"],
        "settings_sha256": hashlib.sha256(settings.encode("ascii")).hexdigest(),
        "format": reference["format"],
        "order": "interleaved_frame_major",
        "count": reference["count"],
        "source": {
            k: reference[f"observed_{k}_pcm_sha256"] for k in ("cleaned", "taken")
        },
        "expected": {
            k: spec["layers_before_manual"][k]["pcm_s32le_sha256"]
            for k in ("cleaned", "taken")
        },
    }


@dataclass(frozen=True)
class Rounding:
    positions: np.ndarray
    units: np.ndarray
    binding: dict

    @classmethod
    def load(cls, dataset: Path, row: dict) -> Rounding:
        spec = row["raw_rebuild"]
        reference = spec["rounding"]
        entry = _read(dataset, row["id"], reference)
        binding = _bindings(spec)
        if row["id"] != spec["track"] or any(entry[k] != v for k, v in binding.items()):
            raise ValueError("Rounding table does not match this recipe")
        if entry["format"] == EXTENDED_CODEC and (
            entry.get("repeat_source") != binding["source"]
            or entry.get("repeat_input_pcm_sha256") != binding["input_pcm_sha256"]
        ):
            raise ValueError("Missing or inconsistent repeated CPU hashes")
        positions, units = _positions(
            entry["encoded"],
            entry["count"],
            spec["frames"] * spec["channels"],
            entry["format"],
        )
        peak = int(np.abs(units).max())
        large = int(np.count_nonzero(np.abs(units) > STANDARD_UNITS))
        if (
            peak > MAX_UNITS
            or peak != reference["max_abs_lsb"]
            or large != reference["above_four_lsb"]
        ):
            raise ValueError("Unexpected rounding magnitude")
        return cls(positions, units, binding)

    def _pcm(self, name: str, signal: np.ndarray) -> np.ndarray:
        spec = self.binding
        expected = spec["input_pcm_sha256"] if name == "input" else spec["source"][name]
        if (
            signal.shape != (spec["frames"], spec["channels"])
            or not np.isfinite(signal).all()
            or pcm_hash(signal) != expected
        ):
            raise ValueError(f"Unrecognized pre-rounding {name} PCM")
        return np.rint(signal * SCALE).astype(np.int32, order="C")

    def apply(
        self, audio: np.ndarray, cleaned: np.ndarray, taken: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        voice = self._pcm("cleaned", cleaned)
        noise = self._pcm("taken", taken)
        if not np.array_equal(voice + noise, self._pcm("input", audio)):
            raise ValueError("The rounded layers do not sum to the filter input")
        noise.ravel()[self.positions] += self.units
        voice.ravel()[self.positions] -= self.units
        result = voice / SCALE, noise / SCALE
        for name, signal in (("cleaned", result[0]), ("taken", result[1])):
            if pcm_hash(signal) != self.binding["expected"][name]:
                raise ValueError(f"Wrong corrected {name} PCM")
        return result
