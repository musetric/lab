# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio import rest_floor, tensors
from musetric_toolkit.denoise_audio.editions import steady_cut_576061 as sc

RATE = 44100


def hiss(seconds: float, level_db: float, seed: int = 0) -> np.ndarray:
    return 10 ** (level_db / 20) * np.random.default_rng(seed).normal(
        size=round(seconds * RATE)
    )


def note(  # noqa: PLR0913
    seconds: float,
    hertz: float,
    first: float,
    last: float,
    falls_db_s: float = 0.0,
    level: float = 0.1,
) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    loud = np.where(
        at < last, 1, 10 ** (-falls_db_s * (at - last) / 20) * (falls_db_s > 0)
    ) * (at >= first)
    return (
        level
        * loud
        * sum(np.sin(2 * np.pi * hertz * step * at) / step for step in range(1, 9))
    )


def level_db(wave: np.ndarray, first: float, last: float) -> float:
    return float(
        10
        * np.log10(
            np.square(wave[round(first * RATE) : round(last * RATE)]).mean() + 1e-20
        )
    )


def frames(first: float, last: float) -> tuple[int, int]:
    return round(first * RATE / nf.HOP), round(last * RATE / nf.HOP)


def kept(
    wave: np.ndarray, places: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    power = tensors.array(nf.power_of(tensors.tensor(wave[:, None])))
    return [
        (first * nf.HOP / RATE, last * nf.HOP / RATE)
        for first, last in nf.without_dying_notes(
            power, [frames(*place) for place in places], RATE
        )
    ]


class NotesInRests(unittest.TestCase):
    def test_the_end_of_a_note_is_no_rest(self) -> None:
        wave = hiss(8, -80) + note(8, 290, 1, 3, 60) + note(8, 330, 5, 6.5)
        self.assertEqual(kept(wave, [(3.15, 3.5)]), [])

    def test_the_room_after_the_end_of_a_note_stays_in_use(self) -> None:
        wave = hiss(8, -70) + note(8, 290, 1, 3, 90) + note(8, 330, 5, 6.5)
        [(first, last)] = kept(wave, [(3.3, 4.8)])
        self.assertGreater(first, 3.35)
        self.assertLess(first, 4.0)
        self.assertAlmostEqual(last, 4.8, delta=0.03)

    def test_a_note_held_through_a_rest_is_no_rest(self) -> None:
        wave = hiss(10, -90) + note(10, 291, 2, 5, level=0.0005) + note(10, 330, 6, 9)
        self.assertEqual(kept(wave, [(3, 3.6), (4, 4.5)]), [])

    def test_a_hum_is_no_note_though_a_loud_sound_was_before(self) -> None:
        at = np.arange(12 * RATE) / RATE
        hum = 0.001 * np.sin(2 * np.pi * 183 * at)
        burst = hiss(12, -20, 3) * ((at > 3) & (at < 4))
        places = [(4.1, 5), (6, 6.4), (9, 9.5)]
        self.assertEqual(len(kept(hiss(12, -70) + hum + burst, places)), 3)

    def test_a_voice_whose_rests_are_ends_of_notes_is_not_cut(self) -> None:
        wave = sum(
            note(24, 220 * 2 ** (step / 12), 1 + 4 * at, 3 + 4 * at, 60)
            for at, step in enumerate((0, 3, 5, 7, 2))
        )
        at = np.arange(len(wave)) / RATE
        shut = np.max([(at > 1 + 4 * n) & (at < 3.7 + 4 * n) for n in range(5)], 0)
        noise, told = sc.steady_cut(((wave + hiss(24, -85)) * shut)[:, None], RATE)
        self.assertEqual(told["floor_known_s"], 0)
        self.assertLess(level_db(noise[:, 0], 0, 24), -110)


class TheFade(unittest.TestCase):
    def test_words_in_a_fade_are_not_cut(self) -> None:
        wave = hiss(24, -60) + sum(
            note(24, hertz, first, first + 1.6)
            for hertz, first in (
                (220, 1),
                (247, 5),
                (262, 9),
                (220, 13),
                (247, 17),
                (262, 18.8),
                (220, 20.6),
                (196, 22.3),
            )
        )
        at = np.arange(len(wave)) / RATE
        faded = wave * 10 ** (-np.clip(at - 18, 0, None) * 9 / 20)
        found = rest_floor.with_the_fade(
            *(
                tensors.tensor(one.astype(np.float32))
                for one in (
                    faded[:, None],
                    np.full((25, nf.BINS), 10 ** (-60 / 10) * 2 / nf.SIZE),
                )
            ),
            np.ones(25, bool),
            RATE,
        )
        self.assertTrue(found[1][:18].all())

    def test_the_floor_follows_a_noise_that_fades(self) -> None:
        wave = hiss(20, -60)
        at = np.arange(len(wave)) / RATE
        audio = tensors.tensor(
            (wave * 10 ** (-np.clip(at - 14, 0, None) * 5 / 20))[:, None].astype(
                np.float32
            )
        )
        floor = (
            nf.power_of(tensors.tensor(wave[:, None].astype(np.float32)))
            .mean(0)[None]
            .repeat(20, 1)
        )
        floors, known = rest_floor.with_the_fade(audio, floor, np.ones(20, bool), RATE)
        self.assertTrue(known.all())
        fell = 10 * np.log10(tensors.array(floors / floor).mean(1))
        self.assertAlmostEqual(fell[10], 0, delta=0.01)
        self.assertAlmostEqual(fell[18], -22.5, delta=4)

    def test_the_noise_goes_down_over_half_a_second_where_it_is_no_longer_known(
        self,
    ) -> None:
        open_at = tensors.array(sc.known_at(20 * RATE, np.arange(21) < 15, RATE))[:, 0]
        self.assertAlmostEqual(open_at[: round(13.95 * RATE)].min(), 1, places=5)
        self.assertAlmostEqual(open_at[round(14.49 * RATE) :].max(), 0, delta=0.05)
        self.assertAlmostEqual(open_at[round(14.25 * RATE)], 0.5, delta=0.05)
        self.assertLess(np.abs(np.diff(open_at)).max(), 1e-4)


if __name__ == "__main__":
    unittest.main()
