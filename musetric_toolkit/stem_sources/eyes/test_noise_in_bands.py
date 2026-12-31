import unittest

from musetric_toolkit.stem_sources.eyes import band_table

QUIET = {
    "under 300 Hz": -80.0,
    "300 to 4000 Hz": -70.0,
    "4 to 16 kHz": -58.0,
    "over 16 kHz": -75.0,
}


def measured(steady: float | None, lowest: float, **more: object) -> dict:
    told = {
        "sounds_s": 60.0,
        "lowest_db": lowest,
        "seconds": 100.0,
        "mean_dbfs": -25.0,
        "loud_dbfs": -20.0,
    }
    if steady is not None:
        told["loudest"] = told["most_often"] = {
            "db": steady,
            "s": 5.0,
            "ranges_db": QUIET,
            "strongest_hz": 6000,
            "strongest_share": 0.02,
        }
    return {**told, **more}


class NoiseInBands(unittest.TestCase):
    def test_a_track_is_clean_only_by_its_lowest_level(self) -> None:
        self.assertEqual(
            band_table.of_track(measured(-70.0, -40.0))[0], band_table.UNKNOWN
        )
        self.assertEqual(
            band_table.of_track(measured(-70.0, -68.0))[0], band_table.CLEAN
        )
        self.assertEqual(
            band_table.of_track(measured(-55.0, -50.0))[0], band_table.SEEN
        )

    def test_noise_is_never_told_louder_than_the_lowest_level(self) -> None:
        self.assertEqual(band_table.of_track(measured(-45.0, -47.0))[2], -47.0)

    def test_a_silent_or_missing_track_is_no_clean_one(self) -> None:
        self.assertEqual(band_table.of_track({"sounds_s": 0.0})[0], "silent")
        self.assertEqual(band_table.of_track(None)[0], band_table.UNKNOWN)

    def test_a_quiet_track_brings_its_noise_down_with_it(self) -> None:
        known = {
            "band": measured(None, -20.0),
            "loud": measured(-55.0, -50.0),
            "soft": measured(-55.0, -50.0),
        }
        told, rows = band_table.band(
            "a",
            "band",
            [{"file": "loud", "gain": 1.0}, {"file": "soft", "gain": 0.1}],
            known,
        )
        self.assertEqual(told["tracks with noise"], 2)
        self.assertAlmostEqual(
            rows[0]["noise, dB under the band"] - rows[1]["noise, dB under the band"],
            20.0,
            places=1,
        )
        self.assertEqual(told["loudest noise"], "hiss in loud")

    def test_not_seen_is_not_clean(self) -> None:
        told, _ = band_table.band(
            "a",
            "band",
            [{"file": "band", "gain": 1.0}],
            {"band": measured(None, -20.0)},
        )
        self.assertEqual(band_table.verdict_of(told, None)[0], band_table.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
