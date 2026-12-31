# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import real_noises

RATE = real_noises.noise.RATE


class RealNoisesTest(unittest.TestCase):
    def test_even_noise_between_two_phrases_is_a_place(self) -> None:
        at = np.arange(9 * RATE) / RATE
        voice = 0.2 * np.sin(2 * np.pi * 220 * at) * (
            (at < 3) | (at > 6)
        ) + np.random.default_rng(1).normal(0, 1e-3, len(at))
        places = real_noises.even_places(voice.astype(np.float32))
        self.assertEqual(len(places), 1)
        self.assertAlmostEqual(places[0]["from"], 3, delta=0.1)
        self.assertAlmostEqual(places[0]["to"], 6, delta=0.1)

    def test_a_muted_pause_holds_no_noise(self) -> None:
        at = np.arange(9 * RATE) / RATE
        voice = 0.2 * np.sin(2 * np.pi * 220 * at) * ((at < 3) | (at > 6))
        self.assertEqual(real_noises.even_places(voice.astype(np.float32)), [])

    def test_a_line_at_twice_the_mains_is_named_mains(self) -> None:
        self.assertEqual(
            real_noises.kinds_of_steady(
                {"steady"}, {"signs": ["line"], "line": {"hz": 120.4}}
            ),
            ["mains"],
        )
        self.assertEqual(
            real_noises.kinds_of_steady(
                {"steady"}, {"signs": ["line"], "line": {"hz": 254.4}}
            ),
            ["line"],
        )

    def test_what_only_one_measure_finds_is_no_steady_noise(self) -> None:
        track = {"song": "zz", "track": "dry_lead", "file": "none", "half": "learning"}
        steady = {("zz", "dry_lead"): {"signs": ["stands still"], "line": None}}
        self.assertEqual(real_noises.rows_of([track], [], steady, {}, {}, None), [])


if __name__ == "__main__":
    unittest.main()
