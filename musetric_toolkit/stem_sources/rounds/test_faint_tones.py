import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds.faint_tones import standing, tones

RATE = 44100


def noise(seconds: float, seed: int = 3) -> np.ndarray:
    return (
        np.random.default_rng(seed)
        .normal(scale=1e-4, size=round(seconds * RATE))
        .astype(np.float32)
    )


def tone(hertz: float, seconds: float, loud: float) -> np.ndarray:
    return (
        loud * np.sin(2 * np.pi * hertz * np.arange(round(seconds * RATE)) / RATE)
    ).astype(np.float32)


class FaintTones(unittest.TestCase):
    def test_plain_noise_has_none(self) -> None:
        self.assertEqual([tones(noise(10, seed), RATE) for seed in range(6)], [[]] * 6)

    def test_a_note_far_under_the_noise_is_found(self) -> None:
        wave = noise(5)
        wave[2 * RATE : 2 * RATE + RATE // 2] += tone(2637, 0.5, 1.6e-5)
        found = tones(wave, RATE)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["hertz"], 2637, delta=15)
        self.assertAlmostEqual(found[0]["at"], 2.1, delta=0.3)

    def test_a_hum_that_never_stops_is_none(self) -> None:
        pieces = [noise(3, seed) + tone(960, 3, 2e-5) for seed in (4, 5, 6)]
        self.assertTrue(tones(pieces[0], RATE))
        self.assertEqual(
            [tones(piece, RATE, standing(pieces, RATE)) for piece in pieces], [[]] * 3
        )

    def test_a_short_piece_is_let_go(self) -> None:
        self.assertEqual(tones(noise(0.2), RATE), [])


if __name__ == "__main__":
    unittest.main()
