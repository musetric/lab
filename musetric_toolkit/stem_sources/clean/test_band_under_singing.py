import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.band_under_singing import Question

RATE, SECONDS, LATE = 44100, 60, 0.0138
AT = np.arange(SECONDS * RATE) / RATE


def played(seed: int) -> np.ndarray:
    dice = np.random.default_rng(seed)
    beats = np.repeat(dice.uniform(0.1, 1, SECONDS * 4), RATE // 4 + 1)[: len(AT)]
    return 0.1 * beats * dice.normal(0, 1, len(AT))


def sung() -> np.ndarray:
    dice = np.random.default_rng(7)
    notes = np.repeat(dice.uniform(150, 400, SECONDS * 2), RATE // 2 + 1)[: len(AT)]
    turn = 2 * np.pi * np.cumsum(notes * (1 + 0.01 * np.sin(2 * np.pi * 5 * AT))) / RATE
    tones = sum(np.sin(part * turn) / part for part in range(1, 25))
    return 0.1 * tones + 1e-5 * dice.normal(0, 1, len(AT))


def leaked(band: np.ndarray, level_db: float) -> np.ndarray:
    return 10 ** (level_db / 20) * np.interp(AT - LATE, AT, band)


class AsksUnderTheSinging(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.voice, cls.band = sung(), played(1)

    def test_a_faint_band_is_found_with_its_time_and_its_level(self) -> None:
        for level_db in (-50.0, -65.0):
            leak = leaked(self.band, level_db)
            answer = Question(self.voice + leak, self.band, 0.05).answer()
            self.assertTrue(answer.found)
            self.assertAlmostEqual(answer.late, LATE, delta=0.0002)
            truth = Question(leak, self.band, 0.05).power.sum()
            told = (
                Question(self.voice + leak, self.band, 0.05)
                .power_left(LATE, True)
                .sum()
            )
            self.assertAlmostEqual(float(10 * np.log10(told / truth)), 0, delta=3)

    def test_a_strange_band_is_not_found(self) -> None:
        sound = self.voice + leaked(self.band, -50.0)
        for seed in range(20, 24):
            self.assertFalse(Question(sound, played(seed), 0.05).answer().found)

    def test_what_could_be_missed_is_louder_than_what_is_there(self) -> None:
        leak = leaked(self.band, -130.0)
        question = Question(self.voice + leak, self.band, 0.05)
        self.assertFalse(question.answer().found)
        truth = Question(1e6 * leak, self.band, 0.05).power.sum() / 1e12
        self.assertGreater(float(question.power_left(LATE, False).sum()), float(truth))

    def test_a_silent_voice_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            Question(self.voice * 0, self.band)


if __name__ == "__main__":
    unittest.main()
