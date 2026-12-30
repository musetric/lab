from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from musetric_toolkit.stem_training import voice_left
from musetric_toolkit.stem_training.song_unet import RATE, STEMS


def sound(seed: int) -> torch.Tensor:
    return 0.1 * torch.randn(2, 4 * RATE, generator=torch.Generator().manual_seed(seed))


class VoiceLeftTests(unittest.TestCase):

    def use_clips(self, rows: list[dict]) -> None:
        catalog = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        (catalog / "voice_left.json").write_text(json.dumps(rows), encoding="utf-8")
        self.enterContext(mock.patch.object(voice_left, "CATALOG", catalog))

    def test_what_is_missing_from_the_voices_is_what_is_told(self) -> None:
        voice, band = (sound(0), sound(1))
        self.assertAlmostEqual(voice_left.left_behind(voice, voice), 0, delta=1e-05)
        self.assertAlmostEqual(voice_left.left_behind(voice, 0 * voice), 1, delta=1e-05)
        self.assertAlmostEqual(
            voice_left.left_behind(voice, 0.7 * voice), 0.3, delta=1e-05
        )
        self.assertAlmostEqual(
            voice_left.left_behind(voice, 0.7 * voice + 0.5 * band), 0.3, delta=0.02
        )

    def test_only_the_sung_moments_count(self) -> None:
        voice = sound(0)
        voice[:, 2 * RATE :] *= 0.001
        found = voice.clone()
        found[:, 2 * RATE + voice_left.FFT :] = 0
        self.assertAlmostEqual(voice_left.left_behind(voice, found), 0, delta=0.0001)

    def test_every_clip_is_read_as_it_is_and_softer_and_another_file_is_refused(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as held:
            folder = pathlib.Path(held)
            np.save(folder / "one.npy", torch.stack([sound(0), sound(1)]).numpy())
            sha = voice_left.hashlib.sha256(
                (folder / "one.npy").read_bytes()
            ).hexdigest()
            heard = []

            def separate(mixture: torch.Tensor) -> torch.Tensor:
                heard.append(mixture)
                return torch.stack(
                    [
                        0.5 * (mixture - sound(1)),
                        *[0 * mixture] * (len(STEMS) - 2),
                        mixture,
                    ]
                )

            self.use_clips(
                [{"song": "one", "file": "one.npy", "sha256": sha, "cliff": True}]
            )
            with mock.patch.object(voice_left, "FOLDER", folder):
                rows = voice_left.measured(
                    types.SimpleNamespace(separate=separate), torch.device("cpu")
                )
            self.assertEqual(
                [(row["song"], row["level"]) for row in rows],
                [("one", 0), ("one", -12)],
            )
            for row in rows:
                self.assertAlmostEqual(row["left"], 50, delta=0.1)
            torch.testing.assert_close(
                heard[1] - sound(1), 10 ** (-12 / 20) * sound(0), atol=1e-06, rtol=0
            )
            with (
                mock.patch.object(voice_left, "FOLDER", folder),
                self.assertRaisesRegex(SystemExit, "not the pinned clip"),
            ):
                voice_left.clip_of({"song": "one", "file": "one.npy", "sha256": "0"})

    def test_networks_are_told_beside_their_partner(self) -> None:
        self.use_clips([dict(song=f"clip-{i}", cliff=i in range(7)) for i in range(16)])
        nets = {
            name: {
                (listed["song"], level): left - level + listed["cliff"]
                for listed in voice_left.listings()
                for level in voice_left.LEVELS
            }
            for name, left in (("partner", 10), ("new", 8))
        }
        lines = voice_left.told(nets, "partner").splitlines()
        self.assertIn(
            "+0 dB, all (16) | +0 dB, cliff (7) | +0 dB, others (9)", lines[1]
        )
        self.assertTrue(
            lines[3].startswith("| partner | 10.4 | 11.0 | 10.0 | 22.4 | 23.0 | 22.0 |")
        )
        self.assertIn(
            "| 8.4 (-2.0 +/- 0.0, less in 16) | 9.0 (-2.0 +/- 0.0, less in 7) |",
            lines[4],
        )


if __name__ == "__main__":
    unittest.main()
