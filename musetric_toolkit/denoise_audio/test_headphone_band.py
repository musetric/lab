# ruff: noqa: PLR2004
import unittest

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

from musetric_toolkit.denoise_audio import headphone_band

RATE, SECONDS = 44100, 36
AT = np.arange(SECONDS * RATE) / RATE
SUNG = [(2.5, 7.0), (10.0, 15.0), (18.0, 23.0), (26.0, 31.0)]
RESTS = [(0.0, 2.4), (7.1, 9.9), (15.1, 17.9), (23.1, 25.9), (31.1, 36.0)]
MUTED = (32.5, 34.5)


def voice() -> np.ndarray:
    sound = np.zeros(len(AT))
    for turn, (start, end) in enumerate(SUNG):
        edge = np.clip(np.minimum(AT - start, end - AT) / 0.05, 0, 1)
        hertz = 220 + 30 * turn + 4 * np.sin(2 * np.pi * 5 * AT)
        phase = 2 * np.pi * np.cumsum(hertz) / RATE
        sound += 0.1 * edge * sum(np.sin(k * phase) / k for k in range(1, 12))
    return sound


def played(seed: int) -> np.ndarray:
    dice = np.random.default_rng(seed)
    beats = np.repeat(dice.uniform(0.2, 1, SECONDS * 8), RATE // 8 + 1)[: len(AT)]
    return (
        0.1
        * beats
        * sosfilt(
            butter(2, [200, 6000], "band", fs=RATE, output="sos"),
            dice.normal(0, 1, len(AT)),
        )
    )


def late(sound: np.ndarray, delay: np.ndarray) -> np.ndarray:
    return np.interp(AT - delay, AT, sound)


class TakesTheBandOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        dice = np.random.default_rng(7)
        cls.voice = voice()
        cls.band = np.stack([played(1), played(2)])
        way = np.zeros(300)
        way[[60, 90, 140]] = 0.02, -0.008, 0.004
        head = 0.0001 * np.sin(2 * np.pi * AT / 30)
        heard = fftconvolve(0.6 * cls.band[0] + 0.4 * cls.band[1], way)[: len(AT)]
        cls.bleed = late(heard, head)
        cls.room = dice.normal(0, 0.00005, len(AT))
        cls.open = ((MUTED[0] > AT) | (MUTED[1] < AT)).astype(float)
        cls.recording = ((cls.voice + cls.bleed + cls.room) * cls.open).astype(
            np.float32
        )
        leak, steps = headphone_band.band_in_the_voice(
            cls.recording, cls.band.astype(np.float32), RESTS
        )
        cls.leak, cls.step = leak[0], steps[0]

    def within(self, start: float, end: float) -> slice:
        return slice(round(start * RATE), round(end * RATE))

    def left(self, start: float, end: float) -> float:
        part = self.within(start, end)
        left = ((self.bleed * self.open - self.leak)[part] ** 2).sum()
        return float(10 * np.log10(left / (self.bleed[part] ** 2).sum()))

    def test_the_band_leaves_the_rests(self) -> None:
        for start, end in RESTS[1:4]:
            self.assertLess(self.left(start + 0.2, end - 0.2), -15)

    def test_the_band_leaves_the_singing_too(self) -> None:
        for start, end in SUNG[1:]:
            self.assertLess(self.left(start + 0.2, end - 0.2), -8)

    def test_a_muted_place_gets_nothing(self) -> None:
        self.assertEqual(
            float(np.abs(self.leak[self.within(MUTED[0] + 0.1, MUTED[1] - 0.1)]).max()),
            0,
        )

    def test_unseen_rests_find_what_is_foretold(self) -> None:
        found = sum(sum(piece.found) for piece in self.step.pieces)
        foretold = sum(sum(piece.foretold) for piece in self.step.pieces)
        self.assertAlmostEqual(found / foretold, 1, delta=0.1)

    def test_a_band_the_singer_did_not_hear_takes_nothing(self) -> None:
        strange = np.stack([played(3), played(4)]).astype(np.float32)
        leak, (step,) = headphone_band.band_in_the_voice(self.recording, strange, RESTS)
        self.assertLess(float((leak**2).mean()), 1e-4 * float((self.bleed**2).mean()))
        self.assertLess(sum(step.shares), 1.5)

    def test_rests_that_are_copies_of_one_another_prove_nothing(self) -> None:
        recording, strange = self.recording.copy(), np.stack([played(5), played(6)])
        first = self.within(RESTS[1][0] - 0.2, RESTS[1][1])
        for start, end in RESTS[2:4]:
            there = self.within(start - 0.2, end)
            recording[there], strange[:, there] = recording[first], strange[:, first]
        leak, _ = headphone_band.band_in_the_voice(
            recording, strange.astype(np.float32), RESTS[1:4]
        )
        self.assertEqual(float(np.abs(leak).max()), 0)

    def test_a_moment_it_would_make_louder_is_left_alone(self) -> None:
        turned = np.where((AT > 20.0) & (AT < 20.4), -1.0, 1.0)
        rests = [*RESTS[:2], (18.1, 22.9), *RESTS[3:]]
        quiet = self.voice * ((AT < 18.0) | (AT > 23.0))
        recording = (quiet + self.bleed * turned + self.room).astype(np.float32)
        (leak,), _ = headphone_band.band_in_the_voice(
            recording, self.band.astype(np.float32), rests
        )
        other = self.within(20.1, 20.3)
        loud = (recording[other] ** 2).sum()
        self.assertLess(((recording - leak)[other] ** 2).sum(), 1.1 * loud)
        for start, end in ((18.3, 19.7), (20.7, 22.7)):
            part = self.within(start, end)
            taken = ((self.bleed - leak)[part] ** 2).sum()
            self.assertLess(taken, 0.03 * (self.bleed[part] ** 2).sum())

    def test_a_side_with_more_of_the_band_gives_more(self) -> None:
        both = np.stack([self.recording, self.recording + 0.5 * self.bleed * self.open])
        leak, steps = headphone_band.band_in_the_voice(
            both.astype(np.float32), self.band, RESTS
        )
        self.assertEqual(len(steps), 2)
        for start, end in RESTS[1:4]:
            part = self.within(start + 0.2, end - 0.2)
            for side, times in zip(leak, (1.0, 1.5), strict=True):
                left = ((times * self.bleed - side)[part] ** 2).sum()
                self.assertLess(left, 0.05 * ((times * self.bleed)[part] ** 2).sum())

    def test_sides_alike_in_the_rests_give_alike(self) -> None:
        wide = self.recording + 0.1 * self.voice * self.open
        both = np.stack([self.recording, wide]).astype(np.float32)
        leak, steps = headphone_band.band_in_the_voice(both, self.band, RESTS)
        self.assertEqual(len(steps), 1)
        np.testing.assert_array_equal(leak[0], leak[1])

    def test_a_leak_turned_down_under_the_singing_is_taken_at_its_level(self) -> None:
        sung = np.abs(self.voice) > 0
        level = 1 - 0.5 * fftconvolve(sung, np.ones(2205) / 2205, "same").clip(0, 1)
        recording = (self.voice + level * self.bleed + self.room).astype(np.float32)
        (leak,), (step,) = headphone_band.band_in_the_voice(recording, self.band, RESTS)
        self.assertEqual(step.way, "by the loudness of the singer")
        for start, end in SUNG[1:]:
            part = self.within(start + 0.2, end - 0.2)
            left = ((level * self.bleed - leak)[part] ** 2).sum()
            self.assertLess(left, 0.15 * ((level * self.bleed)[part] ** 2).sum())

    def test_a_band_that_comes_late_leaves_the_rests_as_well(self) -> None:
        early = np.roll(self.band, -4300, axis=1).astype(np.float32)
        (leak,), (step,) = headphone_band.band_in_the_voice(
            self.recording, early, RESTS
        )
        self.assertAlmostEqual(step.takes[0].late, 4360 / RATE, delta=0.0003)
        self.assertEqual(step.unknown, [])
        for start, end in RESTS[1:4]:
            part = self.within(start + 0.2, end - 0.2)
            left = ((self.bleed * self.open - leak)[part] ** 2).sum()
            self.assertLess(left, 0.03 * (self.bleed[part] ** 2).sum())

    def test_every_take_has_a_filter_of_its_own(self) -> None:
        turn = round(16.5 * RATE)
        other = fftconvolve(
            self.band.mean(0), np.eye(300)[50] * -0.02 + np.eye(300)[95] * 0.01
        )
        later = np.roll(other[: len(AT)], 2000)
        bleed = np.where(np.arange(len(AT)) < turn, self.bleed, later)
        recording = (self.voice + bleed + self.room).astype(np.float32)
        early = np.roll(self.band, -4300, axis=1).astype(np.float32)
        recording[turn - RATE // 2 : turn + RATE // 2] = 0
        rests = [*RESTS[:2], (15.1, 15.9), (17.1, 17.9), *RESTS[3:]]
        (leak,), steps = headphone_band.band_in_the_voice(recording, early, rests)
        self.assertEqual(len(steps), 2)
        for start, end in (RESTS[0], RESTS[1], RESTS[3], RESTS[4]):
            part = self.within(start + 0.2, end - 0.2)
            self.assertLess(
                ((bleed - leak)[part] ** 2).sum(), 0.05 * (bleed[part] ** 2).sum()
            )


if __name__ == "__main__":
    unittest.main()
