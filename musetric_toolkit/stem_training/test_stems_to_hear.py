from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import soundfile as sf
import torch

from musetric_toolkit.stem_training import stems_to_hear
from musetric_toolkit.stem_training.stems_to_hear import (
    hash_of,
    mix_of,
    off_the_mix_db,
    written_and_read,
)

if TYPE_CHECKING:
    import numpy as np


def noise(seed: int, length: int) -> torch.Tensor:
    return 0.05 * torch.randn(2, length, generator=torch.Generator().manual_seed(seed))


def write(path: Path, wave: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.T, 44_100, subtype="PCM_24")
    return hash_of(path)


class StemsToHear(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.object(stems_to_hear, "write", write))

    def test_a_mix_is_the_sum_of_the_pinned_files_and_of_no_others(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root, waves = Path(folder), [noise(1, 3000), noise(2, 2000)]
            for index, wave in enumerate(waves):
                sf.write(
                    root / f"{index}.flac", wave.T.numpy(), 44_100, subtype="PCM_24"
                )
            song = {
                "song": "a",
                "mix": [
                    {"file": f"{index}.flac", "sha256": hash_of(root / f"{index}.flac")}
                    for index in range(2)
                ],
            }
            mix = mix_of(song, root)
            self.assertEqual(mix.shape, (2, 3000))
            self.assertLess(
                float((mix[:, :2000] - waves[0][:, :2000] - waves[1]).abs().max()), 1e-6
            )
            song["mix"][1]["sha256"] = "0"
            with self.assertRaises(SystemExit):
                mix_of(song, root)

    def test_stems_that_miss_the_song_or_touch_full_scale_are_refused(self) -> None:
        voice, band = noise(3, 44_100), noise(4, 44_100)
        self.assertLess(
            off_the_mix_db([voice.numpy(), band.numpy()], (voice + band).numpy()), -100
        )
        with tempfile.TemporaryDirectory() as folder:
            told = written_and_read(
                Path(folder) / "right", {"voice": voice, "band": band}, voice + band
            )
            self.assertEqual(set(told["sha256"]), {"voice", "band"})
            with self.assertRaises(SystemExit):
                written_and_read(
                    Path(folder) / "short",
                    {"voice": voice, "band": 0.9 * band},
                    voice + band,
                )
            loud = 25 * voice.clamp(-0.05, 0.05)
            with self.assertRaises(SystemExit):
                written_and_read(
                    Path(folder) / "loud", {"voice": loud, "band": band}, loud + band
                )
