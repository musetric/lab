from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.mover import (
    BAND,
    MOMENT,
    RATE,
    leaks_of,
    moved,
    shares,
    split,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

SECONDS = 40
LATE = 0.02


def noise(seed: int, low: float, high: float, seconds: float = SECONDS) -> np.ndarray:
    length = int(seconds * RATE)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(length))
    hertz = np.fft.rfftfreq(length, 1 / RATE)
    wave = np.fft.irfft(np.where((hertz > low) & (hertz < high), spectrum, 0), length)
    return wave / np.sqrt((wave**2).mean())


def shown(*places: tuple[float, float]) -> np.ndarray:
    open_ = np.zeros(SECONDS * RATE)
    for start, end in places:
        open_[int(start * RATE) : int(end * RATE)] = 1
    return np.convolve(open_, np.ones(200) / 200, "same")


def stereo(wave: np.ndarray) -> np.ndarray:
    return np.stack([wave, wave]).astype(np.float32)


def late(wave: np.ndarray, db: float) -> np.ndarray:
    return np.concatenate([np.zeros(int(LATE * RATE)), wave])[: len(wave)] * 10 ** (
        db / 20
    )


class MoverTests(unittest.TestCase):

    def setUp(self) -> None:
        swells = 0.2 + np.abs(
            np.sin(np.arange(SECONDS * RATE) / RATE * 2 * np.pi * 0.7)
        )
        self.band = noise(1, 60, 15000) * swells * 0.1
        self.sung = noise(2, 150, 9000) * shown((0, 8), (20, 24), (34, 40)) * 0.1
        self.breath = (
            noise(3, 1500, 9000)
            * shown((13, 13.6), (29, 29.4))
            * 0.1
            * 10 ** (-30 / 20)
        )

    def level(self, wave: np.ndarray, start: float, end: float) -> float:
        return 10 * np.log10(
            (wave[..., int(start * RATE) : int(end * RATE)] ** 2).mean() + 1e-20
        )

    def test_a_leak_leaves_the_pauses_and_the_breath_and_the_singing_stay(self) -> None:
        leak = late(self.band, -45)
        voice = stereo(self.sung + self.breath + leak)
        result = moved(voice, {BAND: (stereo(self.band), LATE)})
        for start, end in ((8.6, 12.7), (14, 19.6), (24.5, 28.7), (29.8, 33.6)):
            self.assertGreater(
                result.open[int(start * RATE) : int(end * RATE)].mean(),
                0.97,
                (start, end),
            )
        for start, end in ((0, 8), (13, 13.6), (20, 24), (29, 29.4), (34, 40)):
            self.assertEqual(
                result.open[int(start * RATE) : int(end * RATE)].max(), 0, (start, end)
            )

    def test_without_a_leak_or_a_floor_nothing_leaves(self) -> None:
        self.assertEqual(
            moved(
                stereo(self.sung + self.breath), {BAND: (stereo(self.band), LATE)}
            ).open.max(),
            0,
        )
        with_leak = stereo(self.sung + self.breath + late(self.band, -45))
        self.assertLess(moved(with_leak, {}).open.mean(), 0.05)

    def test_a_steady_room_is_the_case_without_a_leak(self) -> None:
        room = noise(5, 40, 12000) * 0.1 * 10 ** (-55 / 20)
        result = moved(stereo(self.sung + self.breath + room), {})
        self.assertGreater(result.open[int(9 * RATE) : int(12.5 * RATE)].mean(), 0.97)
        self.assertEqual(result.open[int(13 * RATE) : int(13.6 * RATE)].max(), 0)

    def test_what_leaks_from_the_lead_goes_to_the_lead_and_nothing_is_lost(
        self,
    ) -> None:
        lead = noise(7, 200, 8000) * shown((8, 14), (24, 30)) * 0.1
        backing = stereo(self.sung + late(lead, -40) + late(self.band, -55))
        result = moved(
            backing, {BAND: (stereo(self.band), LATE), "dry_lead": (stereo(lead), LATE)}
        )
        parts = shares(result)
        self.assertGreater(
            parts["dry_lead"][int(9 * RATE) : int(13.5 * RATE)].mean(), 0.9
        )
        self.assertGreater(parts[BAND][int(15.5 * RATE) : int(19.5 * RATE)].mean(), 0.9)
        stored = np.rint(backing * 32767).astype(np.int16)
        left, away = split(stored, parts)
        self.assertTrue(
            np.array_equal(
                left.astype(int) + sum(piece.astype(int) for piece in away.values()),
                stored,
            )
        )
        self.assertGreater(
            self.level(stored / 32767, 9, 13.5) - self.level(left / 32767, 9, 13.5), 20
        )

    def test_a_place_he_named_moves_whole(self) -> None:
        voice = stereo(self.sung + noise(9, 300, 3000) * 0.1 * 10 ** (-35 / 20))
        result = moved(voice, {}, [(9.0, 12.0)])
        inside = result.open[int(9.1 * RATE) : int(11.9 * RATE)]
        self.assertEqual(inside.min(), 1)
        self.assertEqual(shares(result)[BAND][int(10 * RATE)], 1)
        self.assertLess(np.abs(np.diff(result.open)).max(), 1.5 / MOMENT)

    def test_only_what_was_found_is_a_leak(self) -> None:
        rows = [
            {
                "song": "a",
                "track": "backing",
                "source": BAND,
                "found": True,
                "delay_ms": 12.0,
            },
            {
                "song": "a",
                "track": "backing",
                "source": "dry_lead",
                "found": False,
                "delay_ms": 3.0,
            },
            {
                "song": "a",
                "track": "backing",
                "source": "double_harmony",
                "found": True,
                "delay_ms": -4.0,
            },
        ]
        self.assertEqual(
            leaks_of(rows, "a", "backing"), {BAND: 0.012, "double_harmony": 0.0}
        )


if __name__ == "__main__":
    unittest.main()
