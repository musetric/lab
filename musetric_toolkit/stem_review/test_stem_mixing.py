import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_review.mixing import FULL_SCALE, Segment, mix_stem


def store(path: Path, samples: np.ndarray, rate: int) -> Segment:
    sf.write(path, samples, rate, subtype="PCM_24")
    return Segment(
        path, hashlib.sha256(path.read_bytes()).hexdigest(), 1, len(samples) - 1
    )


class TestStemMixing(unittest.TestCase):
    def test_stereo_alignment_snr_and_exact_integer_sum(self) -> None:
        times = np.arange(44102) / 44100
        wave = np.sin(2 * np.pi * 415 * times) * 0.95
        source = np.stack((wave, -wave), axis=1)
        room = np.sin(2 * np.pi * 115 * np.arange(48002) / 48000)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            stem = store(base / "stem.flac", source, 44100)
            noise = store(base / "room.flac", room, 48000)
            result = mix_stem(stem, noise, 6.0)
            self.assertAlmostEqual(result.snr_db, 6, places=4)
            self.assertLess(result.stem_gain, 1)
            self.assertLess(np.abs(result.mixture).max(), FULL_SCALE)
            np.testing.assert_array_equal(result.mixture - result.noise, result.stem)
            np.testing.assert_array_equal(result.noise[:, 0], result.noise[:, 1])
            np.testing.assert_allclose(
                result.stem / FULL_SCALE,
                source[1:-1] * result.stem_gain,
                atol=2 / FULL_SCALE,
            )
            np.testing.assert_array_equal(
                mix_stem(stem, noise, 6.0).mixture, result.mixture
            )

    def test_short_recording_does_not_loop_or_cross_the_selected_interval(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            wave = np.sin(2 * np.pi * 415 * np.arange(44102) / 44100) * 0.25
            stem = store(base / "stem.flac", wave, 44100)
            noise = store(base / "noise.flac", wave[:2000], 48000)
            with self.assertRaises(ValueError):
                mix_stem(stem, noise, 18)
            noise.path.write_bytes(stem.path.read_bytes())
            with self.assertRaises(ValueError):
                noise.read()
