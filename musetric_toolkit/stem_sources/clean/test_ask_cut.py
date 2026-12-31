# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean import ask_cut
from musetric_toolkit.stem_sources.clean.plant_faults import FAULTS

RATE = 44100
PITCH = 220.0


def cut(seconds: int = 24) -> tuple[np.ndarray, np.ndarray]:
    at = np.arange(seconds * RATE) / RATE
    voice = sum(
        np.sin(2 * np.pi * PITCH * partial * at + partial) / partial
        for partial in range(1, 12)
    )
    phrase = np.clip(np.minimum(at % 4 - 0.5, 3 - at % 4) / 0.05, 0, 1)
    room = np.random.default_rng(7).normal(0, 10 ** (-75 / 20), len(at))
    return 0.1 * voice * phrase + room, room


class TestAskCut(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recording, cls.room = cut()
        cls.told = ask_cut.ask(cls.recording, cls.room, RATE)

    def planted(self, name: str) -> dict:
        return ask_cut.ask(*FAULTS[name](self.recording, self.room, RATE), RATE)

    def test_the_true_noise_is_told_open(self) -> None:
        self.assertEqual(self.told["rests"], "open")
        self.assertLess(abs(self.told["between_formants"]["lowest_db"]), 3)
        self.assertLess(abs(self.told["under_lowest_partial"]["f0"] - PITCH), 6)

    def test_hidden_noise_is_told_by_its_level(self) -> None:
        for name, hidden in (("shut rests", 30), ("too little taken", 20)):
            told = self.planted(name)
            self.assertEqual(told["rests"], "shut")
            for question, key in (
                ("between_formants", "lowest_db"),
                ("under_lowest_partial", "under_over_taken_db"),
            ):
                now, was = (row[question][key] for row in (told, self.told))
                self.assertLess(np.abs(np.subtract(now, was) - hidden).max(), 2)

    def test_a_gate_shows_against_the_bare_rests(self) -> None:
        told = self.planted("hard gate")
        self.assertEqual(told["rests"], "open")
        under = told["under_lowest_partial"]["under_over_rest_db"]
        self.assertGreater(min(under), 20)

    def test_a_hard_step_is_named_where_it_stands(self) -> None:
        sound = np.random.default_rng(3).normal(0, 10 ** (-70 / 20), 8 * RATE)
        sound[3 * RATE : 5 * RATE] *= 0.03
        sound[7 * RATE :] += np.sin(np.arange(RATE) * 0.1) * 0.5
        steps = ask_cut.hard_steps(sound, RATE)
        near = {
            row["step"]: row["at_s"]
            for row in sorted(steps, key=lambda row: row["by_db"])
            if row["at_s"] < 6
        }
        self.assertAlmostEqual(near["falls"], 3, delta=0.03)
        self.assertAlmostEqual(near["rises"], 5, delta=0.03)

    def test_too_little_singing_gets_no_word(self) -> None:
        silent = np.zeros(4 * RATE)
        told = ask_cut.ask(silent, silent, RATE)
        self.assertEqual(told["rests"], "look")
        self.assertIsNone(told["between_formants"])
        with self.assertRaises(ValueError):
            ask_cut.ask(silent, silent[1:], RATE)


if __name__ == "__main__":
    unittest.main()
