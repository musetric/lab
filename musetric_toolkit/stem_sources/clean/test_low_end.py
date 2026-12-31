import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean import low_end

RATE = 44100


def tone(
    hertz: float, loud: float, first: float = 0.0, last: float = 12.0
) -> np.ndarray:
    at = np.arange(12 * RATE) / RATE
    return np.repeat(
        (loud * np.sin(2 * np.pi * hertz * at) * ((at >= first) & (at < last)))[
            :, None
        ],
        2,
        1,
    )


class LowEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.voice = tone(300, 0.1, 4, 7)

    def test_what_comes_with_the_singing_goes_back_and_the_pauses_stay_to_the_bit(
        self,
    ) -> None:
        noise = (
            np.round((tone(35, 0.01, 4, 7) + tone(1000, 0.0005)) * low_end.FULL_24)
            / low_end.FULL_24
        )
        changed, told = low_end.given_back(self.voice + noise, noise, RATE)
        self.assertTrue(told["back"])
        self.assertTrue(np.array_equal(changed[: 3 * RATE], noise[: 3 * RATE]))
        self.assertTrue(np.array_equal(changed[8 * RATE :], noise[8 * RATE :]))
        inside = slice(int(4.2 * RATE), int(6.8 * RATE))
        self.assertLess(
            np.square(changed[inside]).mean(),
            1.5 * np.square(tone(1000, 0.0005)[inside]).mean(),
        )

    def test_a_hum_that_goes_on_in_the_pauses_stays_in_the_noise(self) -> None:
        noise = tone(50, 0.01)
        changed, told = low_end.given_back(self.voice + noise, noise, RATE)
        self.assertFalse(told["back"])
        self.assertIs(changed, noise)

    def test_what_is_written_in_24_bits_stays_exact(self) -> None:
        noise = np.round(tone(35, 0.01, 4, 7) * low_end.FULL_24) / low_end.FULL_24
        changed, _ = low_end.given_back(self.voice + noise, noise, RATE)
        self.assertTrue(
            np.array_equal(
                np.round(changed * low_end.FULL_24), changed * low_end.FULL_24
            )
        )

    def test_a_silent_track_is_left_alone(self) -> None:
        silent = np.zeros((RATE, 2))
        self.assertIs(low_end.given_back(silent, silent, RATE)[0], silent)


if __name__ == "__main__":
    unittest.main()
