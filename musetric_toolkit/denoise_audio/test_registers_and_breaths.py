# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import gates, noise_floor, straight
from musetric_toolkit.denoise_audio.editions.steady_cut_576061 import steady_cut
from musetric_toolkit.denoise_audio.rest_floor import gates_that_hold, not_from_breaths
from musetric_toolkit.denoise_audio.tensors import tensor

RATE = 44100


def hiss(seconds: float, level: float, seed: int) -> np.ndarray:
    return level * np.random.default_rng(seed).normal(size=(int(seconds * RATE), 1))


def verse(hertz: float, first: float, last: float, at: np.ndarray) -> np.ndarray:
    turns, sings = np.cumsum(
        hertz * (1 + 0.01 * np.sin(2 * np.pi * 0.9 * at))
    ) / RATE, np.zeros(len(at))
    for begins in np.arange(first, last, 2.5):
        sings += np.clip((at - begins) / 0.03, 0, 1) * np.clip(
            (begins + 1.7 - at) / 0.05, 0, 1
        )
    return (
        sum(0.08 / n**0.7 * np.sin(2 * np.pi * n * turns) for n in range(1, 16)) * sings
    )


def level(
    wave: np.ndarray, first: float, last: float, low: float, high: float
) -> float:
    piece = wave.reshape(len(wave), -1)[round(first * RATE) : round(last * RATE), 0]
    power, hertz = np.abs(
        np.fft.rfft(piece * np.hanning(len(piece)))
    ) ** 2, np.fft.rfftfreq(len(piece), 1 / RATE)
    return float(10 * np.log10(power[(hertz > low) & (hertz < high)].mean() + 1e-30))


def lowered_db(floors: np.ndarray, learned: np.ndarray) -> np.ndarray:
    return 10 * np.log10(floors.mean(1) / learned.mean(1))


class Registers(unittest.TestCase):
    def test_a_low_verse_beside_a_high_one_is_not_taken_for_a_hum(self) -> None:
        at = np.arange(44 * RATE) / RATE
        low, high, hum = (
            verse(130, 4, 16, at),
            verse(265, 18, 42, at),
            3e-3 * np.sin(2 * np.pi * 120 * at),
        )
        audio = (low + high + hum)[:, None] + hiss(44, 3e-4, 71)
        followed, sung = (
            np.asarray(told_by(audio[:, 0], RATE)[1])
            for told_by in (straight.followed, straight.sung)
        )
        early = np.arange(len(sung)) * straight.HOP / RATE < 17.5
        self.assertEqual(followed[early].sum(), 0)
        self.assertGreater(sung[early].mean(), 0.45)
        taken, told = steady_cut(audio, RATE)
        self.assertTrue(any(abs(hertz - 120) < 0.5 for hertz in told["lines_hz"]))
        self.assertLess(
            level(taken, 4, 17.5, 126, 134) - level(low, 4, 17.5, 126, 134), -35
        )
        self.assertLess(
            level(audio - taken, 0.5, 3.8, 117, 123) - level(hum, 0.5, 3.8, 117, 123),
            -40,
        )


class Breaths(unittest.TestCase):
    def test_a_rain_that_fades_out_in_the_next_take_leaves_the_floor_of_this_one(
        self,
    ) -> None:
        at, known = np.arange(27 * RATE) / RATE, np.ones(27, bool)
        rain = hiss(27, 3e-3, 81) * 10 ** (-3 * np.clip((at - 20) / 6, 0, 1))[:, None]
        learned = np.repeat(
            noise_floor.power_of(hiss(20, 3e-3, 82)).mean(0)[None], 27, 0
        )
        floors, told, _ = not_from_breaths(
            rain, learned, known, RATE, ((0, 20), (20, 27))
        )
        self.assertTrue(told.all())
        np.testing.assert_array_equal(floors[:20], learned[:20])
        self.assertLess(lowered_db(floors, learned)[21:].max(), -10)

    def test_too_few_quiet_moments_lower_the_floor_and_refuse_nothing(self) -> None:
        at, known = np.arange(20 * RATE) / RATE, np.ones(20, bool)
        noise, breath = hiss(20, 1e-4, 25), hiss(20, 3e-3, 26)
        quiet = ((at > 8) & (at < 8.07)) | ((at > 12) & (at < 12.07))
        learned = np.repeat(noise_floor.power_of(breath).mean(0)[None], 20, 0)
        floors, told, over = not_from_breaths(
            np.where(quiet[:, None], noise, breath), learned, known, RATE
        )
        self.assertTrue(told.all())
        self.assertGreater(over, 20)
        np.testing.assert_allclose(lowered_db(floors, learned), 7 - over, atol=0.1)


class WeakGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.at = np.arange(32 * RATE) / RATE
        sings = np.clip(cls.at % 4 / 0.02, 0, 1) * np.clip(
            (2 - cls.at % 4) / 0.05, 0, 1
        )
        note = sum(0.1 / n * np.sin(2 * np.pi * 220 * n * cls.at) for n in range(1, 13))
        cls.room = (note * sings)[:, None] + hiss(32, 1e-3, 83)

    def test_two_breaths_that_end_suddenly_are_no_gate_and_stay_in_the_voice(
        self,
    ) -> None:
        breathes = (
            np.isin(self.at // 4, (2, 5)) & (self.at % 4 > 2.5) & (self.at % 4 < 3.2)
        )
        breath = hiss(32, 3e-3, 84) * breathes[:, None]
        audio = self.room + breath
        found = gates.gates_of(audio, RATE)
        self.assertEqual(len(found), 2)
        self.assertLess(max(gate.falls_db for gate in found), gates.ALONE_FALLS_DB)
        taken, told = steady_cut(audio, RATE)
        self.assertEqual(told["gate_shuts_s"], [])
        self.assertGreater(
            level(audio - taken, 10.6, 11.1, 3500, 9000),
            level(breath, 10.6, 11.1, 3500, 9000) - 2,
        )

    def test_a_weak_gate_that_shuts_in_every_rest_holds(self) -> None:
        audio = self.room + hiss(32, 3e-3, 85) * (self.at % 4 < 2.6)[:, None]
        found = gates.gates_of(audio, RATE)
        self.assertGreaterEqual(len(found), 6)
        self.assertLess(max(gate.falls_db for gate in found), gates.ALONE_FALLS_DB)
        self.assertEqual(
            gates_that_hold(tensor(audio.astype(np.float32)), RATE, found), found
        )


if __name__ == "__main__":
    unittest.main()
