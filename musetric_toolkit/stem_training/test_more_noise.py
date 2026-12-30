# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.more_noise import (
    RATE,
    bent,
    calm_pieces,
    faster,
    laid_db,
    leaning,
    leaning_of,
    level_between,
    level_db,
    levels_of,
    long_average,
    loudness,
    moves,
    noise_under,
    over_neighbours,
    own_bands,
    sounding,
    strung,
    without_lines,
)


def hiss(seconds: float, level: float, seed: int = 1) -> np.ndarray:
    return (
        np.random.default_rng(seed)
        .normal(0, level, (round(seconds * RATE), 2))
        .astype(np.float32)
    )


def sung(seconds: float) -> np.ndarray:
    time = np.arange(round(seconds * RATE)) / RATE
    return np.repeat(
        0.2
        * sum(np.sin(2 * np.pi * 220 * n * time) / n for n in range(1, 20))[
            :, None
        ].astype(np.float32),
        2,
        1,
    )


def between(wave: np.ndarray, first: float, last: float) -> np.ndarray:
    return wave[round(first * RATE) : round(last * RATE)]


class MoreNoise(unittest.TestCase):

    def test_a_rest_is_taken_up_to_the_breath_in_it(self) -> None:
        voice = hiss(12, 0.001)
        voice[: 4 * RATE] += sung(4)
        voice[8 * RATE : round(8.4 * RATE)] += hiss(0.4, 0.004, 2)
        places = calm_pieces(voice)
        self.assertEqual(len(places), 2)
        (first, end), (after, last) = places
        self.assertTrue(
            4 <= first < 4.3
            and 7.7 < end <= 8.0
            and (8.4 <= after < 8.7)
            and (last > 11.8),
            places,
        )

    def test_a_breath_moves_and_steady_noise_does_not(self) -> None:
        self.assertFalse(moves(levels_of(hiss(5, 0.01))[0]).any())
        breath = hiss(5, 0.01)
        breath[2 * RATE : round(2.2 * RATE)] *= 2.5
        self.assertTrue(moves(levels_of(breath)[0]).any())

    def test_a_fading_echo_is_no_noise(self) -> None:
        voice = np.concatenate(
            [
                sung(4),
                hiss(3, 0.01)
                * np.linspace(1, 0.15, 3 * RATE, dtype=np.float32)[:, None],
            ]
        )
        self.assertFalse(
            [place for place in calm_pieces(voice) if place[1] - place[0] > 1.2]
        )

    def test_the_strung_noise_has_no_holes_and_no_steps(self) -> None:
        noise = strung(
            [hiss(0.7, 0.01, 1), hiss(1.3, 0.03, 2)],
            20 * RATE,
            np.random.default_rng(5),
        )
        self.assertEqual(noise.shape, (20 * RATE, 2))
        self.assertFalse(moves(levels_of(noise)[0]).any())

    def test_faster_is_higher_and_as_loud(self) -> None:
        wave = sung(2)
        quick = faster(wave, 1.25)
        self.assertEqual(len(quick), round(len(wave) / 1.25))
        self.assertEqual(
            int(np.abs(np.fft.rfft(quick[:, 0])).argmax() * RATE / len(quick)), 275
        )
        self.assertAlmostEqual(level_db(quick), level_db(wave), delta=0.1)

    def test_the_noise_stands_as_deep_as_asked_and_is_silent_where_the_file_is(
        self,
    ) -> None:
        voice = sung(12)
        voice[5 * RATE : 7 * RATE] = 0
        noise, speed = noise_under(
            voice, [hiss(1, 0.01), hiss(2, 0.02)], -30, np.random.default_rng(3), []
        )
        self.assertTrue(0.8 <= speed <= 1.25)
        self.assertEqual(float(np.abs(between(noise, 5, 7)).max()), 0)
        self.assertAlmostEqual(
            level_db(between(noise, 1, 4)) - loudness(levels_of(voice)[1]),
            -30,
            delta=0.5,
        )
        self.assertGreater(
            level_db(between(noise, 4.5, 4.98)), level_db(between(noise, 1, 4)) - 1
        )

    def test_a_crossing_of_zero_is_no_silence(self) -> None:
        voice = sung(1)
        voice[1000:1003] = 0
        self.assertEqual(float(sounding(voice)[500:1500].min()), 1)

    def test_the_rounding_of_a_file_is_silence_and_a_faint_hiss_is_none(self) -> None:
        voice = sung(6)
        voice[2 * RATE : 3 * RATE] = hiss(1, 2e-05)
        voice[4 * RATE : 5 * RATE] = hiss(1, 0.0001)
        gate = sounding(voice)
        self.assertEqual(float(between(gate, 2.05, 2.95).max()), 0)
        self.assertEqual(float(between(gate, 4, 5).min()), 1)

    def test_one_channel_twice_stays_one_channel_twice(self) -> None:
        noise, _ = noise_under(
            sung(3), [hiss(1, 0.01)], -40, np.random.default_rng(3), None
        )
        self.assertTrue((noise[:, 0] == noise[:, 1]).all())

    def test_where_a_noise_lies(self) -> None:

        def leans(steady: dict | None, found: list[dict]) -> float:
            return leaning(own_bands(steady, found))

        self.assertAlmostEqual(
            leans({"pauses": {"low": -52.0, "high": -49.0}, "still": None}, []), 3
        )
        self.assertEqual(
            leans(
                {
                    "pauses": None,
                    "still": {"bands": {"20-45": -50.0, "125-200": -60.0}},
                },
                [],
            ),
            -15,
        )
        self.assertAlmostEqual(
            leans(
                {
                    "pauses": None,
                    "still": {
                        "bands": {"125-200": -53.0, "200-400": -53.0, "400-800": -53.0}
                    },
                },
                [],
            ),
            3,
            delta=0.05,
        )
        self.assertEqual(leans(None, [{"part": "hiss", "db": -46.0}]), 15)
        self.assertEqual(
            leans({"pauses": None, "still": None}, [{"hz": 60.0, "db": -46.0}]), -15
        )
        self.assertEqual(leans(None, []), 0)
        self.assertEqual(
            own_bands(
                {"pauses": None, "still": {"bands": {"45-80": -29.0}}},
                [
                    {"part": "low", "db": -28.0},
                    {"hz": 60.0, "db": -29.0},
                    {"part": "hiss", "db": -40.0},
                ],
            ),
            [(20.0, 200.0, -28.0), (200.0, 20000.0, -40.0)],
        )
        self.assertGreater(leaning_of([hiss(1, 0.01)]), 14)

    def test_a_lent_noise_is_bent_towards_the_own_one(self) -> None:
        pieces = [hiss(1, 0.01, 1), hiss(2, 0.01, 2)]
        halves = [(20.0, 200.0, -50.0), (200.0, 20000.0, -45.0)]
        told = [
            level_between(bent(pieces, halves), first, last)
            for first, last, _ in halves
        ]
        self.assertAlmostEqual(told[1] - told[0], 5, delta=2.5)
        bands = [
            (200.0, 400.0, -60.0),
            (400.0, 800.0, -62.0),
            (800.0, 1600.0, -64.0),
            (1600.0, 3200.0, -66.0),
        ]
        told = [
            level_between(bent(pieces, bands), first, last) for first, last, _ in bands
        ]
        for step, asked in zip(np.diff(told), (-2, -2, -2), strict=False):
            self.assertAlmostEqual(step, asked, delta=1.2)
        self.assertIs(bent(pieces, bands[:1]), pieces)
        rising = [(20.0, 45.0, -70.0), (45.0, 80.0, -60.0), (80.0, 125.0, -50.0)]
        plain, turned = (
            level_between(some, 1000, 8000) for some in (pieces, bent(pieces, rising))
        )
        self.assertAlmostEqual(turned, plain, delta=0.3)

    def test_a_still_line_goes_down_to_the_hiss_beside_it(self) -> None:
        time = np.arange(40 * RATE) / RATE
        hum = sum(
            np.sin(2 * np.pi * hertz * time) for hertz in (60, 180, 1000, 5000, 15734)
        )[:, None].astype(np.float32)
        plain = hiss(40, 0.01)
        dirty = strung(
            [
                part + plain[at * RATE : (at + 2) * RATE]
                for at, part in (
                    (at, 0.004 * hum[at * RATE : (at + 2) * RATE])
                    for at in range(0, 40, 2)
                )
            ],
            40 * RATE,
            np.random.default_rng(4),
        )
        self.assertGreater(over_neighbours(long_average(dirty)).max(), 20)
        clean = without_lines(dirty)
        self.assertLess(over_neighbours(long_average(clean))[20:].max(), 5)
        self.assertFalse(moves(levels_of(clean)[0]).any())
        self.assertAlmostEqual(
            level_between([clean], 2000, 4000),
            level_between([dirty], 2000, 4000),
            delta=0.3,
        )

    def test_never_over_the_most(self) -> None:
        self.assertEqual(
            [laid_db(own, 10, -20) for own in (-22.5, -28.2, -49.0)], [-20, -20, -39.0]
        )


if __name__ == "__main__":
    unittest.main()
