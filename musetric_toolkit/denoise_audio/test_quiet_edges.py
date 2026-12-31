# ruff: noqa: PLR2004
import unittest
from unittest import mock

import numpy as np

from musetric_toolkit.denoise_audio.edges import quiet_edges
from musetric_toolkit.denoise_audio.editions import steady_cut_576061 as steady_cut

RATE = 44100


def hiss(seconds: float, level_db: float, seed: int) -> np.ndarray:
    return 10 ** (level_db / 20) * np.random.default_rng(seed).normal(
        size=(round(seconds * RATE), 2)
    )


def strings(seconds: float, rests: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    dies = 10 ** (-(at % 1.7) * 14 / 20)[:, None]
    tones = sum(0.08 / n * np.sin(2 * np.pi * 165 * n * at) for n in range(1, 40))[
        :, None
    ]
    sound = (tones + hiss(seconds, -38, 11)) * dies
    for begins, ends in rests:
        sound[round(begins * RATE) : round(ends * RATE)] = 0
    return sound


def level_db(wave: np.ndarray, first: float, last: float) -> float:
    piece = wave[round(first * RATE) : round(last * RATE), 0]
    power, hertz = np.abs(
        np.fft.rfft(piece * np.hanning(len(piece)))
    ) ** 2, np.fft.rfftfreq(len(piece), 1 / RATE)
    return float(
        10
        * np.log10(power[(hertz > 3000) & (hertz < 12000)].mean() / len(piece) + 1e-30)
    )


def between_two_silences() -> np.ndarray:
    return np.concatenate(
        [
            hiss(4.3, -105, 1),
            strings(30, ((3.0, 4.4), (23.0, 24.4))) + hiss(30, -75, 2),
            hiss(1, -105, 3),
        ]
    )


class Edges(unittest.TestCase):
    def test_the_near_silence_around_a_song_is_found_to_a_hundredth(
        self,
    ) -> None:
        begins, ends = quiet_edges(between_two_silences(), RATE)
        self.assertAlmostEqual(begins / RATE, 4.3, delta=0.01)
        self.assertAlmostEqual(ends / RATE, 34.3, delta=0.01)

    def test_a_song_is_cut_by_its_own_hiss_and_not_by_the_silence_beside_it(
        self,
    ) -> None:
        audio = between_two_silences()
        voice, _ = steady_cut.steady_cut(audio, RATE)
        noise, told = steady_cut.steady_cut(audio, RATE, sings=False)
        with mock.patch.object(
            steady_cut, "quiet_edges", lambda wave, rate: (0, len(wave))
        ):
            unguarded, _ = steady_cut.steady_cut(audio, RATE, sings=False)
        for first in (7.4, 27.4):
            hiss_db = level_db(audio, first, first + 1.2)
            for taken in (voice, noise):
                self.assertLess(abs(level_db(taken, first, first + 1.2) - hiss_db), 1.5)
            self.assertLess(level_db(unguarded, first, first + 1.2), hiss_db - 15)
        self.assertEqual(len(noise), len(audio))
        self.assertEqual(np.abs(noise[: 4 * RATE]).max(), 0)
        self.assertEqual([round(one, 1) for one in told["edges_s"]], [4.3, 34.3])

    def test_a_room_as_quiet_as_the_rests_is_no_edge(self) -> None:
        audio = np.concatenate(
            [
                np.zeros((10 * RATE, 2)),
                strings(60, ((20.0, 22.0),)),
                np.zeros((5 * RATE, 2)),
            ]
        ) + hiss(75, -75, 4)
        self.assertEqual(quiet_edges(audio, RATE), (0, len(audio)))

    def test_the_room_round_a_voice_that_sings_once_is_no_edge(self) -> None:
        audio = np.concatenate(
            [np.zeros((40 * RATE, 2)), hiss(12, -30, 5), np.zeros((30 * RATE, 2))]
        ) + hiss(82, -75, 6)
        self.assertEqual(quiet_edges(audio, RATE), (0, len(audio)))

    def test_silence_written_between_the_phrases_does_not_cost_a_voice_its_floor(
        self,
    ) -> None:
        for written in (0.0, 10 ** (-105 / 20)):
            audio = np.concatenate(
                [np.zeros((4 * RATE, 2)), strings(60), np.zeros((3 * RATE, 2))]
            ) + hiss(67, -75, 8)
            for begins in range(14, 60, 10):
                audio[begins * RATE : (begins + 3) * RATE] = written * hiss(3, 0, 9)
            self.assertEqual(quiet_edges(audio, RATE), (0, len(audio)))

    def test_digital_silence_is_no_edge(self) -> None:
        audio = np.concatenate(
            [
                np.zeros((3 * RATE, 2)),
                strings(60) + hiss(60, -75, 7),
                np.zeros((3 * RATE, 2)),
            ]
        )
        self.assertEqual(quiet_edges(audio, RATE), (0, len(audio)))


if __name__ == "__main__":
    unittest.main()
