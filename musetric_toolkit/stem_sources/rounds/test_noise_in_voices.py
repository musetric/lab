# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import noise_in_voices as noise

SECONDS = 48


class NoiseInVoicesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = np.random.default_rng(1)
        self.time = np.arange(noise.RATE * SECONDS) / noise.RATE
        singing = (
            (self.time % 8 < 4)
            * np.clip((self.time % 8) / 0.05, 0, 1)
            * np.clip((4 - self.time % 8) / 0.05, 0, 1)
        )
        phase = (
            2
            * np.pi
            * np.cumsum(
                220
                * 2
                ** (
                    np.sin(2 * np.pi * 5 * self.time) / 40
                    + np.floor(self.time / 8) / 12
                )
            )
            / noise.RATE
        )
        self.voice = (
            0.1 * singing * sum(np.sin(phase * step) / step for step in range(1, 12))
        )
        self.room = self.draw.normal(0, 1e-5, len(self.time))
        self.silence = np.zeros(len(self.time), np.float32)

    def found(
        self, added: np.ndarray, others: np.ndarray | None = None
    ) -> dict[str, dict]:
        voice = (self.voice + self.room + added).astype(np.float32)
        finds = noise.finds(
            voice, self.silence if others is None else others.astype(np.float32)
        )
        return {
            f"{find['kind']} {find['value'].get('part', '')}".strip(): find
            for find in finds
        }

    def hit(self, start: float, seconds: float) -> np.ndarray:
        return np.exp(-np.maximum(self.time - start, 0) / seconds) * (
            self.time >= start
        )

    def test_a_clean_voice_has_no_noise(self) -> None:
        self.assertEqual(self.found(np.zeros(len(self.time))), {})

    def test_an_empty_track_gives_nothing(self) -> None:
        self.assertEqual(noise.finds(self.silence, self.silence), [])

    def test_a_line_is_found_with_its_frequency_and_level(self) -> None:
        line = self.found(0.001 * np.sin(2 * np.pi * 500 * self.time))["line"]
        self.assertAlmostEqual(line["value"]["hz"], 500, delta=0.5)
        self.assertAlmostEqual(
            line["value"]["db"],
            float(noise.decibels(5e-7 / noise.loudness(self.voice.astype(np.float32)))),
            delta=1.5,
        )

    def test_a_note_of_the_band_is_no_line_but_the_mains_are(self) -> None:
        for hertz, names in ((523.3, set()), (120.0, {"line"})):
            tone = np.sin(2 * np.pi * hertz * self.time)
            self.assertEqual(
                set(self.found(0.001 * tone, 0.1 * tone + self.room)), names
            )

    def test_a_voice_that_holds_one_note_is_no_line(self) -> None:
        note = sum(
            np.sin(2 * np.pi * 297.8 * step * self.time) / step for step in range(1, 6)
        )
        finds = noise.finds((0.1 * note + self.room).astype(np.float32), self.silence)
        self.assertNotIn("line", {find["kind"] for find in finds})

    def test_a_line_under_the_singing_of_a_gated_voice_is_found(self) -> None:
        gate = self.time % 8 < 5.5
        voice = (
            (self.voice + self.room + 0.001 * np.sin(2 * np.pi * 60 * self.time)) * gate
        ).astype(np.float32)
        line = next(
            find for find in noise.finds(voice, self.silence) if find["kind"] == "line"
        )
        self.assertAlmostEqual(line["value"]["hz"], 60, delta=0.5)
        self.assertEqual(line["value"]["seen_in"], "under the singing")

    def test_hiss_is_a_floor_heard_in_the_pauses(self) -> None:
        hiss = self.found(self.draw.normal(0, 0.0015, len(self.time)))["floor hiss"]
        self.assertLess(hiss["value"]["changes_db"], 1)
        self.assertEqual(len(hiss["places"]), 4)
        for each in hiss["places"]:
            self.assertGreater(each["from"] % 8, 3.5)

    def test_a_low_hum_is_a_low_floor(self) -> None:
        spectrum = np.fft.rfft(self.draw.normal(0, 1, len(self.time)))
        hertz = np.fft.rfftfreq(len(self.time), 1 / noise.RATE)
        spectrum[(hertz < 30) | (hertz > 150)] = 0
        hum = np.fft.irfft(spectrum, len(self.time))
        found = self.found(0.002 * hum / hum.std())
        self.assertIn("floor low", found)
        self.assertNotIn("floor hiss", found)

    def test_a_car_in_a_pause_is_from_outside(self) -> None:
        car = (
            0.004
            * np.exp(-(((self.time - 22) / 0.8) ** 2))
            * np.sin(2 * np.pi * 70 * self.time)
        )
        places = self.found(car)["outside rises in the pauses"]["places"]
        self.assertEqual(len(places), 1)
        self.assertTrue(places[0]["from"] < 22 < places[0]["to"])

    def test_a_click_in_a_pause_is_found_and_a_breath_is_not(self) -> None:
        click = 0.05 * self.hit(14, 0.004) * self.draw.normal(0, 1, len(self.time))
        breath = (
            0.01
            * np.exp(-(((self.time - 30) / 0.2) ** 2))
            * self.draw.normal(0, 1, len(self.time))
        )
        found = self.found(click + breath)
        self.assertEqual(set(found), {"click"})
        self.assertAlmostEqual(found["click"]["places"][0]["from"], 14, delta=0.02)
        self.assertEqual(len(found["click"]["places"]), 1)
        self.assertEqual(found["click"]["value"]["before_a_breath"], 0)

    def test_a_click_right_before_a_breath_is_told_apart(self) -> None:
        click = 0.05 * self.hit(14, 0.004) * self.draw.normal(0, 1, len(self.time))
        breath = (
            0.002
            * np.exp(-(((self.time - 14.4) / 0.2) ** 2))
            * self.draw.normal(0, 1, len(self.time))
        )
        self.assertEqual(
            self.found(click + breath)["click"]["value"]["before_a_breath"], 1
        )

    def test_breath_on_the_microphone_is_found_and_a_leaking_drum_is_not(self) -> None:
        blows = sum(self.hit(8 * phrase + 1, 0.05) for phrase in range(6)) * np.sin(
            2 * np.pi * 30 * self.time
        )
        self.assertEqual(self.found(0.2 * blows)["pop"]["value"]["count"], 6)
        self.assertNotIn("pop", self.found(0.2 * blows, 0.5 * blows + self.room))


if __name__ == "__main__":
    unittest.main()
