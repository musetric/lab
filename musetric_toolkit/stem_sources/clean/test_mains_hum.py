# ruff: noqa: PLR2004
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean.mains_hum import (
    alone,
    asked_lines,
    asked_of,
    from_mains,
    spectrum_of,
    under_the_playing,
)

RATE, HUM = 44100, (60, 120, 180, 300)


class AskedLines(unittest.TestCase):
    def test_no_pretended_line_lies_near_one_of_the_mains(self):
        lines = asked_lines()
        self.assertEqual(
            {hertz for hertz, real in lines if real and hertz < 200},
            {50, 60, 100, 120, 150, 180},
        )
        self.assertTrue(
            all(
                from_mains(hertz) == 0 if real else from_mains(hertz) >= 5
                for hertz, real in lines
            )
        )
        self.assertGreater(
            sum(not real for _, real in lines), sum(real for _, real in lines)
        )

    def test_a_line_that_only_the_playing_covers_is_not_called_gone(self):
        rests = {"db": -80.0}
        plays = {"swing_db": 30.0, "share": 0.2, "over_db": 1.0, "hz": 60.0}
        self.assertEqual(
            under_the_playing(60.0, rests, plays | {"db": -60.0}), "covered"
        )
        self.assertEqual(
            under_the_playing(60.0, rests, plays | {"db": -81.0}), "at its level"
        )
        self.assertEqual(under_the_playing(60.0, rests, plays | {"db": -95.0}), "gone")
        self.assertEqual(
            under_the_playing(60.0, None, plays | {"db": -95.0}), "not known"
        )

    def test_a_line_is_alone_unless_another_multiple_of_its_mains_stands_too(self):
        lines = [{"hz": hertz} for hertz in (60.0, 550.0, 660.0)]
        self.assertEqual([alone(line, lines) for line in lines], [False, True, False])


class InASong(unittest.TestCase):
    def of(self, hum_db: float) -> dict:
        at = np.arange(40 * RATE) / RATE
        voice = sum(0.1 / n * np.sin(2 * np.pi * 236.4 * n * at) for n in range(1, 9))
        voice *= np.clip(np.minimum(at % 8 - 4, 8 - at % 8) / 0.05, 0, 1)
        hum = sum(np.sin(2 * np.pi * hertz * at + hertz) for hertz in HUM)
        hiss = 1e-4 * np.random.default_rng(4).normal(size=len(at))
        file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "voice.wav"
        wave = voice + hiss + 10 ** (hum_db / 20) * hum
        sf.write(file, wave, RATE, subtype="PCM_24")
        return asked_of(spectrum_of(file))

    def test_a_hum_is_found_and_goes_on_under_the_singing(self):
        row = self.of(-50)
        lines = {line["hz"]: line for line in row["lines"]}
        self.assertLessEqual(set(HUM), set(lines))
        self.assertTrue(lines[60]["in_rests"])
        self.assertEqual(lines[60]["under_the_playing"], "goes on")
        self.assertEqual(row["pretend_found"], 0)

    def test_a_voice_without_a_hum_has_no_line(self):
        row = self.of(-300)
        self.assertGreater(row["rests_s"], 5)
        self.assertEqual((row["lines"], row["pretend_found"]), ([], 0))


if __name__ == "__main__":
    unittest.main()
