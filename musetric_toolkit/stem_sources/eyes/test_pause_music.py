import unittest

import numpy as np

from musetric_toolkit.stem_sources.eyes import pause_music
from musetric_toolkit.stem_sources.eyes import pause_music_told as told

NOTHING = {"open": 0.4, "predicted": None, "moves": None}


def row(band: str, steady: float | None, wide: float) -> dict:
    def each(value):
        return {
            "open": 9.0,
            "predicted": (
                value
                if value is None
                else {
                    "score": value,
                    "under_noise_db": -12.0,
                    "under_voice_db": -60.0,
                    "delay_ms": 9.0,
                }
            ),
            "moves": None,
        }

    return {
        "song": "a1",
        "track": "voices",
        "band": band,
        "steady": each(steady),
        "wide": each(wide),
    }


class PauseMusicTest(unittest.TestCase):
    def test_the_bar_is_what_a_wrong_song_reached(self):
        bars = told.bars_of(
            [
                row(told.WRONG, 3.0, 4.0),
                row(told.WRONG, 2.0, 5.5),
                row(told.OWN, 90.0, 90.0),
            ]
        )
        self.assertEqual(
            (bars["steady", "predicted"], bars["wide", "predicted"]), (3.0, 5.5)
        )
        self.assertEqual(told.told(row(told.OWN, 3.0, 5.0), bars)["answer"], "not seen")
        heard = told.told(row(told.OWN, 3.1, 5.0), bars)
        self.assertEqual(
            (heard["answer"], heard["ways"], heard["under_noise_db"]),
            ("heard", ["steady predicted"], -12.0),
        )

    def test_the_level_under_the_voice_splits_the_finds(self):
        self.assertEqual(
            [
                told.how_loud({"under_voice_db": level})
                for level in (-40.0, -55.0, -60.0, None)
            ],
            [
                "louder than 50 dB under the voice",
                "50 to 60 dB under",
                "more than 60 dB under",
                "heard, too faint for a level",
            ],
        )

    def test_no_pause_is_not_called_clean(self):
        bars = told.bars_of([row(told.WRONG, 3.0, 4.0)])
        self.assertEqual(
            told.told({**row(told.OWN, None, 1.0), "steady": NOTHING}, bars)["answer"],
            "too little pause",
        )

    def test_a_planted_band_lies_as_far_under_the_noise_as_asked(self):
        rate = pause_music.RATE
        time = np.arange(4 * rate) / rate
        voice, band = (
            np.sin(2 * np.pi * hertz * time).astype("float32") for hertz in (1000, 1700)
        )
        rows = [{"kind": "steady", "from": 1.0, "to": 3.0, "in": [0.5, 3.5]}]
        laid = pause_music.planted(voice, band, rows, 20.0) - voice
        middle = slice(round(1.5 * rate), round(2.5 * rate))
        self.assertAlmostEqual(
            10 * np.log10(np.mean(laid[middle] ** 2) / np.mean(voice[middle] ** 2)),
            -20,
            delta=0.5,
        )
        self.assertEqual(np.abs(laid[: round(0.019 * rate)]).max(), 0)


if __name__ == "__main__":
    unittest.main()
