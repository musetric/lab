import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import single_sounds

RATE = single_sounds.noise.RATE
SECONDS = 12


def sung_voice() -> np.ndarray:
    at = np.arange(SECONDS * RATE) / RATE
    tone = sum(np.sin(2 * np.pi * 220 * part * at) / part for part in range(1, 9)) * 0.1
    gain = np.interp(at, [0, 0.05, 3.9, 4, 8, 8.1, SECONDS], [0, 1, 1, 0, 0, 1, 1])
    draw = np.random.default_rng(1)
    return (tone * gain + draw.normal(0, 3e-4, len(at))).astype(np.float32)


def with_sound(voice: np.ndarray, at: float, sound: np.ndarray) -> np.ndarray:
    out = voice.copy()
    start = int(at * RATE)
    out[start : start + len(sound)] += sound.astype(np.float32)
    return out


def knock(peak: float = 0.05) -> np.ndarray:
    at = np.arange(int(0.12 * RATE)) / RATE
    return peak * np.sin(2 * np.pi * 180 * at) * np.exp(-at / 0.015)


def breath(peak: float = 0.02) -> np.ndarray:
    count = int(0.4 * RATE)
    draw = np.random.default_rng(2)
    noise = np.convolve(draw.normal(0, 1, count), np.ones(8) / 8, "same")
    return peak * noise * np.sin(np.pi * np.arange(count) / count) ** 2


class SingleSoundsTest(unittest.TestCase):
    def found(self, voice: np.ndarray, others: np.ndarray | None = None) -> list[dict]:
        found = single_sounds.single_sounds(
            voice, np.zeros_like(voice) if others is None else others
        )
        return [
            sound
            for sound in found["sounds"]
            if not sound["mouth"] and not sound["edge"]
        ]

    def test_a_knock_in_a_pause_is_found_at_its_place(self) -> None:
        found = self.found(with_sound(sung_voice(), 6, knock()))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["from"], 6, delta=0.05)

    def test_a_pause_with_nothing_in_it_holds_nothing(self) -> None:
        self.assertEqual(self.found(sung_voice()), [])

    def test_a_breath_is_no_single_sound(self) -> None:
        self.assertEqual(self.found(with_sound(sung_voice(), 6, breath())), [])

    def test_a_knock_that_the_band_plays_too_belongs_to_the_band(self) -> None:
        others = with_sound(
            np.random.default_rng(3).normal(0, 1e-3, SECONDS * RATE).astype(np.float32),
            6,
            knock(0.5),
        )
        self.assertEqual(self.found(with_sound(sung_voice(), 6, knock()), others), [])

    def test_a_knock_under_the_singing_is_not_looked_for(self) -> None:
        self.assertEqual(self.found(with_sound(sung_voice(), 2, knock())), [])

    def test_a_smack_of_the_lips_before_a_breath_is_of_the_mouth(self) -> None:
        at = np.arange(int(0.03 * RATE)) / RATE
        smack = 0.04 * np.sin(2 * np.pi * 2500 * at) * np.exp(-at / 0.004)
        voice = with_sound(with_sound(sung_voice(), 6, smack), 6.08, breath(0.006))
        sounds = single_sounds.single_sounds(voice, np.zeros_like(voice))["sounds"]
        self.assertEqual([sound["mouth"] for sound in sounds], [True])

    def test_a_silent_track_has_no_answer(self) -> None:
        self.assertIsNone(
            single_sounds.single_sounds(
                np.zeros(RATE, np.float32), np.zeros(RATE, np.float32)
            )
        )


if __name__ == "__main__":
    unittest.main()
