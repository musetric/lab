# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import leak_filter as lf
from musetric_toolkit.stem_sources.sources import delays

RATE = 44100


def noise(seed: int, size: float, seconds: float) -> np.ndarray:
    return (
        size * np.random.default_rng(seed).standard_normal(round(seconds * RATE))
    ).astype(np.float32)


def sung(seconds: float, rests: tuple[tuple[float, float], ...]) -> np.ndarray:
    wave = noise(1, 0.1, seconds)
    for start, stop in rests:
        wave[round(start * RATE) : round(stop * RATE)] = 0
    return wave + noise(2, 1e-4, seconds)


class DelaysTests(unittest.TestCase):
    rests = tuple((at, at + 1.0) for at in range(2, 40, 5))

    def test_a_leak_heard_only_in_the_rests_is_named_with_its_delay(self) -> None:
        band = noise(3, 0.1, 42)
        found = delays.delays_of(
            lf.voice_of(
                sung(42, self.rests)
                + 0.0006 * delays.moved_finely(band, 0.02703, len(band))
            ),
            band,
        )
        self.assertTrue(found.heard)
        self.assertEqual(len(found.takes), 1)
        self.assertAlmostEqual(found.takes[0][2], 0.02703, delta=0.00003)

    def test_a_source_that_is_not_there_is_not_heard(self) -> None:
        self.assertFalse(
            delays.delays_of(lf.voice_of(sung(42, self.rests)), noise(4, 0.1, 42)).heard
        )

    def test_an_echo_louder_than_the_direct_sound_does_not_take_its_place(self) -> None:
        band, wave = noise(5, 0.1, 42), sung(42, self.rests)
        for late, size in ((0.004, 0.006), (0.0152, 0.009)):
            wave = wave + size * delays.moved_finely(band, late, len(band))
        found = delays.delays_of(lf.voice_of(wave), band)
        self.assertEqual(len(found.takes), 1)
        self.assertAlmostEqual(found.takes[0][2], 0.004, delta=0.00003)

    def test_a_delay_that_jumps_is_named_on_both_sides_of_the_seam(
        self,
    ) -> None:
        band, wave = noise(6, 0.1, 42), sung(42, self.rests)
        heard = np.where(
            np.arange(len(band)) < 21 * RATE,
            delays.moved_finely(band, 0.0187, len(band)),
            delays.moved_finely(band, 0.0195, len(band)),
        )
        found = delays.delays_of(
            lf.voice_of((wave + 0.006 * heard).astype(np.float32)), band
        )
        self.assertEqual(
            [round(1000 * late, 1) for _, _, late in found.takes], [18.7, 19.5]
        )
        self.assertTrue(18 <= found.takes[0][1] <= 22, found.takes)

    def test_two_far_seams_are_found_and_nothing_is_sure_beside_them(self) -> None:
        source, length = noise(23, 0.1, 40), 40 * RATE
        lates = ((0, 13, 1367), (13, 27, 441), (27, 40, 476))
        leak = np.concatenate(
            [
                0.05 * lf.moved(source, late, length)[start * RATE : stop * RATE]
                for start, stop, late in lates
            ]
        )
        found = delays.delays_of(lf.voice_of(noise(24, 0.01, 40) + leak), source)
        self.assertEqual(len(found.takes), 3)
        for (start, _, heard), (begin, _, late) in zip(
            found.takes, lates, strict=False
        ):
            self.assertAlmostEqual(1000 * heard, 1000 * late / RATE, delta=0.02)
            self.assertAlmostEqual(start, begin, delta=0.3)
        self.assertTrue(
            any(begin <= 13 <= end for begin, end in found.unsure), found.unsure
        )

    def test_an_echo_whose_loudness_changes_makes_no_seam(self) -> None:
        source, length = noise(25, 0.1, 40), 40 * RATE
        louder = np.where(np.arange(length) < 20 * RATE, 1.0, 0.5).astype(np.float32)
        voice = noise(26, 0.01, 40) + 0.005 * (
            louder * lf.moved(source, 441, length)
            + (1.5 - louder) * lf.moved(source, 1000, length)
        )
        self.assertEqual(
            len(delays.delays_of(lf.voice_of(voice.astype(np.float32)), source).takes),
            1,
        )

    def test_a_source_that_repeats_itself_is_not_named_too_early(self) -> None:
        once = noise(35, 0.1, 42)
        band = once + 0.9 * lf.moved(once, 529, len(once))
        found = delays.delays_of(
            lf.voice_of(
                sung(42, self.rests)
                + 0.006 * delays.moved_finely(band, 0.030, len(band))
            ),
            band,
        )
        self.assertAlmostEqual(found.takes[0][2], 0.030, delta=0.00003)

    def test_a_source_moved_take_by_take_stands_where_it_was_heard(self) -> None:
        band = noise(7, 0.1, 6)
        moved = delays.as_heard(band, ((0.0, 3.0, 0.010), (3.0, 6.0, 0.025)), len(band))
        for inside, late in (
            (slice(RATE, 2 * RATE), 0.010),
            (slice(4 * RATE, 5 * RATE), 0.025),
        ):
            np.testing.assert_allclose(
                moved[inside],
                delays.moved_finely(band, late - delays.AHEAD_S, len(band))[inside],
                atol=1e-5,
            )


if __name__ == "__main__":
    unittest.main()
