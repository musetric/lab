# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import noise_audit as audit
from musetric_toolkit.stem_sources.rounds import steady_floor as steady

RATE = steady.noise.RATE


class SteadyFloorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.time = np.arange(RATE * 60) / RATE
        self.draw = np.random.default_rng(1)
        phase = (
            2
            * np.pi
            * np.cumsum(
                220
                * 2
                ** (
                    np.sin(2 * np.pi * 5 * self.time) / 40
                    + np.floor(self.time / 3) % 7 / 12
                )
            )
            / RATE
        )
        self.sung = 0.1 * sum(np.sin(phase * step) / step for step in range(1, 12))
        self.noise = self.draw.normal(0, 6e-4, len(self.time))
        self.sings = np.clip(np.minimum(self.time % 4, 3 - self.time % 4) / 0.05, 0, 1)

    def signs(self, wave: np.ndarray, line: dict | None = None) -> list[str]:
        return steady.steady(wave.astype(np.float32), line)["signs"]

    def test_a_clean_voice_has_none(self) -> None:
        self.assertEqual(self.signs(self.sung * self.sings), [])

    def test_a_noise_under_a_voice_that_never_rests_is_found(self) -> None:
        self.assertIn("stands still", self.signs(self.sung + self.noise))

    def test_a_noise_with_pauses_ends_them_all_on_one_level(self) -> None:
        found = steady.steady(
            (self.sung * self.sings + self.noise).astype(np.float32), None
        )
        self.assertEqual(found["signs"], ["stands still", "pauses end on it"])
        self.assertAlmostEqual(
            found["pauses"]["db"],
            float(
                steady.noise.decibels(
                    6e-4**2
                    * 16000
                    / 22050
                    / steady.noise.loudness(self.sung.astype(np.float32))
                )
            ),
            delta=2,
        )

    def test_a_noise_that_is_muted_in_the_long_pauses_is_found_by_the_short_ones(
        self,
    ) -> None:
        open_gate = self.time < 30
        self.assertIn(
            "pauses end on it",
            self.signs((self.sung * self.sings + self.noise) * open_gate),
        )

    def test_a_line_counts_only_when_it_is_loud_enough(self) -> None:
        clean = self.sung * self.sings
        for level, signs in ((-58.0, ["line"]), (-70.0, [])):
            self.assertEqual(
                self.signs(clean, {"hz": 50.0, "db": level, "seen_in": "pauses"}), signs
            )

    def test_a_held_note_is_no_noise(self) -> None:
        self.assertEqual(self.signs(0.1 * np.sin(2 * np.pi * 220 * self.time)), [])


class HalvesTest(unittest.TestCase):
    def test_all_songs_of_a_singer_fall_on_one_side(self) -> None:
        singers = {"one": "Ann", "two": "Ann", "three": "Ben", "four": "Cid"}
        drawn = audit.sides(
            list(singers),
            [
                {"song": "one", "kinds": ["click"]},
                {"song": "three", "kinds": ["click"]},
            ],
            singers,
        )
        self.assertEqual(set(drawn), {"Ann", "Ben", "Cid"})
        self.assertNotEqual(drawn["Ann"], drawn["Ben"])


if __name__ == "__main__":
    unittest.main()
