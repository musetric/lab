# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import bleed

SECONDS = 60
LENGTH = bleed.RATE * SECONDS
TIME = np.arange(LENGTH) / bleed.RATE
BEAT = 0.5


def band(
    draw: np.random.Generator, notes: np.ndarray, harmonics: tuple[float, ...]
) -> np.ndarray:
    hertz = 220 * 2 ** (np.repeat(notes, round(BEAT * bleed.RATE))[:LENGTH] / 12)
    turn = 2 * np.pi * np.cumsum(hertz) / bleed.RATE
    tone = sum(
        size * np.sin(number * turn + draw.uniform(0, 6))
        for number, size in enumerate(harmonics, 1)
    )
    return 0.05 * tone * np.exp(-3 * (TIME % BEAT))


class BleedTest(unittest.TestCase):
    def setUp(self) -> None:
        draw = np.random.default_rng(1)
        self.draw = draw
        self.notes = draw.integers(0, 25, round(SECONDS / BEAT))
        self.band = band(
            draw, self.notes, (1, 0.7, 0.5, 0.4, 0.3)
        ) + 0.02 * draw.normal(0, 1, LENGTH) * np.exp(-20 * (TIME % BEAT))
        sings = (TIME % 6) < 3
        self.voice = np.where(
            sings,
            band(draw, draw.integers(0, 25, len(self.notes)), (1, 1, 1, 1)) * 2,
            0,
        )
        self.air = draw.normal(0, 1e-4, LENGTH)

    def found(self, voice: np.ndarray, **others: np.ndarray) -> dict[str, dict]:
        waves = {
            "backing": voice.astype(np.float32),
            "instrumental": self.band.astype(np.float32),
            **{name: wave.astype(np.float32) for name, wave in others.items()},
        }
        return {
            row["source"]: row
            for row in bleed.of_waves("x", waves)
            if row["track"] == "backing" and row["found"]
        }

    def test_a_faint_copy_of_the_band_is_found_with_its_level_and_delay(self) -> None:
        leak = 0.01 * np.roll(self.band, round(0.02 * bleed.RATE))
        found = self.found(self.voice + self.air + leak)["instrumental"]
        loud = np.percentile(
            bleed.level(self.voice.astype(np.float32), LENGTH // bleed.HOP - 1), 90
        )
        self.assertAlmostEqual(found["delay_ms"], 20, delta=8)
        self.assertAlmostEqual(
            found["db"], 20 * np.log10(np.sqrt((leak**2).mean()) / loud), delta=3
        )
        self.assertGreater(found["share"], 5 * found["chance"])
        for place in found["places"]:
            self.assertTrue(3 <= round(place["to"] - place["from"], 1) <= 5)

    def test_breath_that_falls_on_the_beat_is_no_leak(self) -> None:
        breath = self.draw.normal(0, 0.003, LENGTH) * np.exp(-6 * (TIME % BEAT))
        self.assertEqual(self.found(self.voice + self.air + breath), {})

    def test_a_steady_hum_is_no_leak(self) -> None:
        hum = sum(
            0.001 * np.sin(2 * np.pi * 50 * number * TIME) for number in range(1, 20)
        )
        self.assertEqual(self.found(self.voice + self.air + hum), {})

    def test_the_lead_in_the_backing_is_told_from_the_band(self) -> None:
        lead = band(
            self.draw, self.draw.integers(0, 25, len(self.notes)), (1, 1, 0.5, 0.5)
        )
        found = self.found(
            self.voice + self.air + 0.01 * np.roll(lead, 300), dry_lead=lead
        )
        self.assertEqual(set(found), {"dry_lead"})

    def test_another_band_with_the_same_notes_is_other_music(self) -> None:
        guide = band(self.draw, self.notes, (0.6, 1, 0.2, 0.7))
        found = self.found(
            self.voice
            + self.air
            + 0.01 * np.roll(guide * np.sin(2 * np.pi * 3 * TIME), 900)
        )
        self.assertEqual(set(found), {"other"})

    def test_a_voice_without_sound_gives_nothing(self) -> None:
        self.assertEqual(self.found(np.zeros(LENGTH)), {})
        self.assertEqual(self.found(self.voice), {})


if __name__ == "__main__":
    unittest.main()
