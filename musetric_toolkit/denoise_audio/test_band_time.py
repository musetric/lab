# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import band_time

RATE, SECONDS = 44100, 40
AT = np.arange(SECONDS * RATE) / RATE
RESTS = [
    (start, start + 2.6) for start in (0.4, 5.0, 10.0, 15.0, 22.0, 27.0, 32.0, 36.0)
]
SILENT = (18.5, 20.5)


def played(seed: int) -> np.ndarray:
    dice = np.random.default_rng(seed)
    beats = np.repeat(dice.uniform(0.1, 1, SECONDS * 4), RATE // 4 + 1)[: len(AT)]
    return 0.1 * beats * dice.normal(0, 1, len(AT))


def heard(
    band: np.ndarray, first: float, then: float, turn: float = 19.5
) -> np.ndarray:
    dice, sung = np.random.default_rng(11), np.ones(len(AT))
    for start, end in RESTS:
        sung[(start < AT) & (end > AT)] = 0
    late = [np.interp(AT - way, AT, band) for way in (first, then)]
    sound = 0.02 * np.where(turn > AT, *late) + 0.0015 * dice.normal(0, 1, len(AT))
    sound += 0.2 * sung * np.sin(2 * np.pi * 220 * AT)
    return sound * ((SILENT[0] > AT) | (SILENT[1] < AT))


def pasted(start: float) -> slice:
    return slice(round((start - 0.3) * RATE), round((start + 2.7) * RATE))


class TellsWhenTheBandIsHeard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.band = played(1)

    def test_one_time_holds_through_the_song(self) -> None:
        for late in (0.0973, -0.3, 0.0015):
            (take,) = band_time.takes_in(heard(self.band, late, late), self.band, RESTS)
            self.assertAlmostEqual(take.late, late, delta=0.0001)
            self.assertLess(take.start, 0.5)
            self.assertGreater(take.end, 38.5)

    def test_two_takes_have_two_times(self) -> None:
        takes = band_time.takes_in(heard(self.band, 0.0973, 0.125), self.band, RESTS)
        self.assertEqual([round(take.late, 4) for take in takes], [0.0973, 0.125])
        self.assertLess(takes[0].end, 18)
        self.assertGreater(takes[1].start, 22)

    def test_a_strange_band_has_no_time(self) -> None:
        sound = heard(self.band, 0.0973, 0.125)
        for seed in range(20, 32):
            self.assertEqual(band_time.takes_in(sound, played(seed), RESTS), [])

    def test_a_time_of_one_half_alone_does_not_count(self) -> None:
        sound = heard(self.band, 0.0973, 0.0973)
        for start, end in RESTS[1::2]:
            within = (start < AT) & (end > AT)
            sound[within] = 0.002 * np.random.default_rng(3).normal(0, 1, within.sum())
        pieces, rows = band_time.told_by(
            sound, self.band, band_time.pieces_of(RESTS[:2])
        )
        self.assertEqual(len(pieces), 4)
        halves = band_time.best_of(rows[:2]), band_time.best_of(rows[2:])
        self.assertFalse(band_time.Take(0, 8, 0.0973, 4, 900, halves).holds)

    def test_a_rest_pasted_in_again_is_known_and_a_steady_tone_is_none(self) -> None:
        sound = heard(self.band, 0.0973, 0.0973) + 0.01 * np.sin(2 * np.pi * 1200 * AT)
        sound[pasted(27.0)] = sound[pasted(10.0)]
        kinds = band_time.copies_among(sound, band_time.pieces_of(RESTS))
        self.assertEqual(kinds, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 10, 11, 12, 13])

    def test_a_rest_pasted_in_again_tells_the_time_once(self) -> None:
        sound, band = heard(self.band, 0.0973, 0.0973), self.band.copy()
        (own,) = band_time.takes_in(sound, band, RESTS)
        for start, _ in RESTS[1:]:
            sound[pasted(start)], band[pasted(start)] = (
                sound[pasted(0.4)],
                band[pasted(0.4)],
            )
        (take,) = band_time.takes_in(sound, band, RESTS)
        self.assertEqual((own.pieces, take.pieces), (16, 2))
        self.assertLess(take.told, own.told / 4)

    def test_the_band_is_put_to_its_time_take_by_take(self) -> None:
        sound = heard(self.band, 0.0973, 0.125)
        takes = band_time.takes_in(sound, self.band, RESTS)
        parts, unknown = band_time.by_takes(sound, self.band[None], takes)
        self.assertEqual((len(parts), unknown), (2, []))
        for start, late in (
            (5.0, 0.0973),
            (17.0, 0.0973),
            (21.5, 0.125),
            (36.0, 0.125),
        ):
            first, back = round(start * RATE), round(
                (late - band_time.FIRST_SOUND) * RATE
            )
            moved, other = (part[0] for part in (parts if late < 0.1 else parts[::-1]))
            there = moved[0, first : first + RATE]
            self.assertEqual(float(np.abs(other[0, first : first + RATE]).max()), 0)
            apart = [
                float(np.abs(there - self.band[first - way : first - way + RATE]).max())
                for way in range(back - 2, back + 3)
            ]
            self.assertEqual(min(apart), 0)

    def test_between_two_takes_without_a_silence_nothing_is_known(self) -> None:
        sound = heard(self.band, 0.0973, 0.125) + 0.01 * np.sin(2 * np.pi * 330 * AT)
        takes = band_time.takes_in(sound, self.band, RESTS)
        parts, ((start, end),) = band_time.by_takes(sound, self.band[None], takes)
        self.assertAlmostEqual(start, takes[0].end)
        self.assertAlmostEqual(end, takes[1].start)
        for moved, reach in parts:
            self.assertEqual(
                float(np.abs(moved[0, int(start * RATE) + 1 : int(end * RATE)]).max()),
                0,
            )
            self.assertEqual(band_time.within([(start, end)], reach), [])

    def test_a_band_the_filter_reaches_is_not_moved(self) -> None:
        sound = heard(self.band, 0.004, 0.004)
        takes = band_time.takes_in(sound, self.band, RESTS)
        self.assertEqual(len(takes), 1)
        ((band, reach),), unknown = band_time.by_takes(sound, self.band, takes)
        self.assertIs(band, self.band)
        self.assertEqual((reach, unknown), ([(0.0, SECONDS)], []))

    def test_a_time_that_comes_back_belongs_to_the_same_take(self) -> None:
        takes = [
            band_time.Take(start, start + 8, late, 4, 900, (late, late))
            for start, late in ((0, 0.1), (10, 0.12), (20, 0.1004))
        ]
        parts, _ = band_time.by_takes(self.band, self.band, takes)
        self.assertEqual([len(reach) for _, reach in parts], [2, 1])


if __name__ == "__main__":
    unittest.main()
