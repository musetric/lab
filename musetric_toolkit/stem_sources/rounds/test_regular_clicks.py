import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import regular_clicks as clicks

RATE = clicks.RATE
BEAT = 0.5


def laid(moments, sound: np.ndarray, seconds: float) -> np.ndarray:
    wave = np.zeros(round(seconds * RATE))
    for moment in moments:
        start = round(moment * RATE)
        part = wave[start : start + len(sound)]
        part += sound[: len(part)]
    return wave


class RegularClicksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = np.random.default_rng(3)
        self.seconds = 80
        time = np.arange(round(0.02 * RATE)) / RATE
        self.click = 0.01 * np.sin(2 * np.pi * 1200 * time) * np.exp(-time / 0.004)
        self.drum = (
            0.3
            * self.draw.normal(0, 1, round(0.08 * RATE))
            * np.exp(-np.arange(round(0.08 * RATE)) / RATE / 0.02)
        )
        time = np.arange(round(2.7 * RATE)) / RATE
        self.phrase = (
            0.1
            * np.sin(2 * np.pi * 220 * time)
            * np.minimum(1, np.minimum(time, 2.7 - time) / 0.03)
        )
        self.voice = laid(
            np.arange(0, self.seconds, 5.3), self.phrase, self.seconds
        ) + self.draw.normal(0, 1e-4, round(self.seconds * RATE))
        self.band = clicks.envelopes(
            laid(np.arange(0, self.seconds, BEAT), self.drum, self.seconds).astype(
                np.float32
            )
        )

    def asked(self, moments) -> tuple[dict, dict]:
        own, _, _ = clicks.ticks(
            clicks.envelopes(
                (self.voice + laid(moments, self.click, self.seconds)).astype(
                    np.float32
                )
            )
        )
        times = own[:, 0]
        self.assertGreater(len(times), 20)
        return clicks.regular(times), clicks.with_band(times, self.band)

    def test_a_metronome_is_regular_and_on_the_beat(self) -> None:
        alone, band = self.asked(np.arange(0.1, self.seconds - 1, BEAT))
        self.assertGreater(alone["strength"], 0.95)
        self.assertGreater(band["on_beat"], 0.95)

    def test_a_knock_of_the_body_is_not_on_the_beat(self) -> None:
        moments = np.cumsum(0.53 + self.draw.normal(0, 0.036, 140))
        alone, band = self.asked(moments[moments < self.seconds - 1])
        self.assertLess(alone["strength"], 0.8)
        self.assertLess(band["on_beat"], band["chance"] + 0.1)

    def test_a_faint_metronome_shows_in_its_own_band(self) -> None:
        hiss = self.voice + self.draw.normal(0, 1e-3, len(self.voice))
        time = np.arange(round(0.03 * RATE)) / RATE
        faint = 7e-4 * np.sin(2 * np.pi * 1500 * time)
        wave = (
            hiss + laid(np.arange(0.1, self.seconds - 1, BEAT), faint, self.seconds)
        ).astype(np.float32)
        self.assertLess(len(clicks.ticks(clicks.envelopes(wave))[0]), 10)
        found = clicks.in_one_band(wave)
        self.assertEqual({tuple(row["hertz"]) for row in found}, {(1400, 1760)})
        self.assertIn("folding", [row["by"] for row in found])
        times = found[-1]["period"] / BEAT
        self.assertAlmostEqual(times, round(times), delta=0.02)
        self.assertEqual(clicks.in_one_band(hiss.astype(np.float32)), [])

    def test_a_quiet_voice_has_no_ticks(self) -> None:
        own, _, _ = clicks.ticks(clicks.envelopes(self.voice.astype(np.float32)))
        self.assertEqual(len(own), 0)

    def test_pasted_copies_count_once(self) -> None:
        times = np.sort(self.draw.uniform(0, 40, 30))
        self.assertLessEqual(
            len(clicks.without_copies(np.concatenate([times, times + 60.0]))), 33
        )


if __name__ == "__main__":
    unittest.main()
