import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean.breaths import breaths_of, by_thirds

RATE, SECONDS = 44100, 14
BREATHS = ((3.0, 3.8, 14.0), (8.0, 8.6, 10.0))
NOTES = ((4.2, 6.0), (9.0, 11.0))


class Breaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        at = np.arange(SECONDS * RATE) / RATE
        cls.noise = 1e-3 * np.random.default_rng(1).normal(size=(len(at), 1))
        wind = 1e-3 * np.random.default_rng(2).normal(size=(len(at), 1))

        def gate(first, last):
            return np.clip(np.minimum(at - first, last - at) / 0.03, 0, 1)

        cls.breath = sum(
            wind * (10 ** (over_db / 20) * gate(first, last))[:, None]
            for first, last, over_db in BREATHS
        )
        note = sum(
            0.2 / step * np.sin(2 * np.pi * 220 * step * at) for step in range(1, 30)
        ) * sum(gate(first, last) for first, last in NOTES)
        cls.voice = cls.breath + note[:, None]
        frames = np.arange(0, SECONDS, 0.01)
        cls.pitched = np.any(
            [(frames > first) & (frames < last) for first, last in NOTES], axis=0
        )

    def read(self, recording: np.ndarray, cleaned: np.ndarray) -> list[dict]:
        return [
            by_thirds(recording, cleaned, RATE, breath)
            for breath in breaths_of(recording, RATE, self.pitched)
            if breath["judged"]
        ]

    def test_it_finds_the_breaths_and_not_the_notes(self) -> None:
        found = breaths_of(self.voice + self.noise, RATE, self.pitched)
        self.assertEqual(len(found), len(BREATHS))
        for breath, (first, last, _) in zip(found, BREATHS, strict=False):
            self.assertTrue(breath["judged"])
            self.assertAlmostEqual(breath["at_s"][0], first, delta=0.06)
            self.assertAlmostEqual(breath["at_s"][1], last, delta=0.06)

    def test_the_true_voice_is_right(self) -> None:
        for told in self.read(self.voice + self.noise, self.voice):
            self.assertAlmostEqual(told["median_db"], 0, delta=0.5)
            self.assertAlmostEqual(told["whole_db"], 0, delta=0.4)

    def test_a_softer_breath_is_lost_breath(self) -> None:
        for told in self.read(self.voice + self.noise, self.voice - 0.3 * self.breath):
            self.assertAlmostEqual(told["median_db"], 20 * np.log10(0.7), delta=0.5)

    def test_noise_that_is_left_reads_as_noise(self) -> None:
        soft = self.read(self.voice + self.noise, self.voice + self.noise)[1]
        self.assertAlmostEqual(soft["median_db"], 10 * np.log10(1.1), delta=0.3)
        self.assertGreater(soft["most_noise_db"][0], soft["median_db"])

    def test_rooms_that_differ_judge_nothing(self) -> None:
        louder = np.where(np.arange(SECONDS * RATE) < 3.5 * RATE, 1.0, 1.6)[:, None]
        self.assertFalse(
            breaths_of(self.voice + self.noise * louder, RATE, self.pitched)[0][
                "judged"
            ]
        )

    def test_digital_silence_is_no_room(self) -> None:
        self.assertEqual(
            [breath["judged"] for breath in breaths_of(self.voice, RATE, self.pitched)],
            [False] * len(breaths_of(self.voice, RATE, self.pitched)),
        )


if __name__ == "__main__":
    unittest.main()
