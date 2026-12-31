import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from musetric_toolkit.stem_sources.eyes import judge_sheets, pause_music, pause_noise


def piece(first: float, last: float, track: str = "dry_lead") -> dict:
    return {"from": first, "to": last, "track": track}


class Repeating:
    def __init__(self, again: list[tuple[float, float]]):
        self.wave, self.again = np.zeros(10), again

    def copies(self, wave: np.ndarray, own_at: int | None) -> list[tuple[float, float]]:
        return self.again


class NoiseTest(unittest.TestCase):
    def test_mains_and_the_whine_of_a_device_are_no_lone_tones(self):
        for hertz in (50, 60, 100.8, 120.3, 180, 250, 300, 121.0):
            self.assertTrue(pause_noise.is_mains(hertz, 2.7), hertz)
        for hertz in (90.0, 78.1, 463, 279.9, 1833, 2530.2):
            self.assertFalse(pause_noise.is_mains(hertz, 2.7), hertz)
        self.assertTrue(pause_noise.is_whine(3001.2, 2.7))
        self.assertFalse(pause_noise.is_whine(1833, 2.7))

    def test_a_place_that_was_marked_is_touched_from_both_sides(self):
        self.assertTrue(pause_noise.touching(piece(1, 2), [(1.99, 3)]))
        self.assertTrue(pause_noise.touching(piece(1, 2), [(0, 0.99)]))
        self.assertFalse(pause_noise.touching(piece(1, 2), [(2.1, 3), (0, 0.9)]))

    def test_the_limit_takes_the_longest_first_and_no_crumbs(self):
        kept, over = pause_noise.limited(
            [piece(0, 0.3), piece(1, 4), piece(5, 7)], 4.05
        )
        self.assertEqual(
            [(row["from"], row["to"]) for row in kept], [(1, 4), (5, 6.05)]
        )
        self.assertAlmostEqual(over, 5.3 - 4.05)

    def test_a_pasted_pause_counts_once(self):
        tracks = {"dry_lead": Repeating([(50.0, 0.99)])}
        kept, copies = pause_noise.once(
            [piece(10, 12), piece(50.2, 51.8), piece(70, 71)], tracks
        )
        self.assertEqual([row["from"] for row in kept], [10, 70])
        self.assertEqual([row["from"] for row in copies], [50.2])

    @patch.object(pause_noise, "cleaner_tests", lambda: ["e11"])
    def test_a_singer_stays_in_one_half_and_check_singers_are_never_learned_from(self):
        halves, check = {"known": "learning", "kept": "testing"}, {"asked"}
        self.assertEqual(
            pause_noise.half_of("a1", {"known"}, halves, check), "learning"
        )
        self.assertEqual(
            pause_noise.half_of("a1", {"known", "kept"}, halves, check), "testing"
        )
        self.assertEqual(
            pause_noise.half_of("a1", {"known", "asked"}, halves, check), "testing"
        )
        self.assertEqual(
            pause_noise.half_of("e11", {"nobody"}, halves, check), "testing"
        )
        self.assertEqual(
            pause_noise.half_of("a1", {"nobody"}, halves, check), "learning"
        )

    def test_an_answer_is_kept_only_for_the_same_question(self):
        task = {"song": "a1", "kept": Path("one"), "voices": {"voices": [piece(1, 2)]}}
        self.assertEqual(
            pause_noise.asked_for(task),
            pause_noise.asked_for({**task, "kept": Path("two")}),
        )
        self.assertNotEqual(
            pause_noise.asked_for(task),
            pause_noise.asked_for({**task, "voices": {"voices": [piece(1, 3)]}}),
        )

    def test_a_tone_that_sinks_after_the_singing_may_be_its_tail(self):
        time = np.arange(8000) / 16000
        held, sinks = np.sin(2 * np.pi * 500 * time), np.sin(
            2 * np.pi * 500 * time
        ) * 10 ** (-time)

        def tail(wave, since):
            return pause_noise.may_be_a_tail(wave, 16000, [(500.0, 4.0)], since)

        self.assertTrue(tail(sinks, 1.0))
        self.assertFalse(tail(held, 1.0))
        self.assertTrue(tail(held, 0.1))
        self.assertFalse(tail(sinks, 3.0))
        self.assertFalse(pause_noise.may_be_a_tail(sinks, 16000, [], 0.1))

    def test_what_falls_after_something_loud_goes_out(self):
        rate = 16000
        noise = np.random.default_rng(1).standard_normal(8000) * 0.001
        falls = noise * 10 ** (-np.arange(8000) / 8000 * 8 / 20)
        self.assertTrue(
            pause_noise.still_falls(np.resize([0.1, -0.1], 4800), falls, rate)
        )
        self.assertFalse(
            pause_noise.still_falls(np.resize([0.1, -0.1], 4800), noise, rate)
        )
        self.assertFalse(
            pause_noise.still_falls(np.resize([0.001, -0.001], 4800), falls, rate)
        )

    def test_a_known_leak_has_to_lie_far_under_the_noise(self):
        row = {"noise_db": -50.0, "leak_in_pauses": {}}
        self.assertTrue(pause_noise.deep_enough(row))
        self.assertTrue(
            pause_noise.deep_enough({**row, "leak_in_pauses": {"instrumental": -71.0}})
        )
        self.assertFalse(
            pause_noise.deep_enough(
                {
                    **row,
                    "leak_in_pauses": {"instrumental": -71.0},
                    "leak_under_singing": {"instrumental": [-65.0, -3.0]},
                }
            )
        )
        self.assertFalse(
            pause_noise.deep_enough({**row, "leak_in_pauses": {"instrumental": None}})
        )
        self.assertFalse(
            pause_noise.deep_enough(
                {**row, "noise_db": None, "leak_in_pauses": {"instrumental": -90.0}}
            )
        )

    def test_every_piece_says_what_it_holds(self):
        plain, toned = {**piece(1, 2), "tones": []}, {
            **piece(1, 2),
            "tones": [(90.0, 3.0)],
        }
        self.assertEqual(pause_noise.holds(plain, True, False, []), ["pure"])
        self.assertEqual(pause_noise.holds(toned, True, True, []), ["tone", "band"])
        self.assertEqual(
            pause_noise.holds(plain, False, False, [(0, 9, "band")]), ["band"]
        )
        self.assertEqual(
            pause_noise.holds(toned, False, False, [(5, 9, "band")]),
            ["tone", "not asked"],
        )

    def test_one_way_of_hearing_the_band_is_enough(self):
        self.assertTrue(
            pause_noise.is_heard({"predicted": {"score": 13.0}, "moves": None})
        )
        self.assertTrue(
            pause_noise.is_heard({"predicted": {"score": 0.3}, "moves": {"score": 7.0}})
        )
        self.assertFalse(
            pause_noise.is_heard({"predicted": {"score": 2.0}, "moves": {"score": 1.0}})
        )


class MusicTest(unittest.TestCase):
    def test_only_steady_places_stand_open_and_not_right_behind_the_singing(self):
        rows = [
            {"kind": kind, "from": first, "to": last, "in": [1.0, 5.0]}
            for kind, first, last in (
                ("tail", 1.0, 1.5),
                ("breath", 1.5, 2.0),
                ("steady", 2.0, 3.0),
            )
        ]
        self.assertEqual(
            pause_music.open_places(rows, pause_music.STRICT, False), [(2.02, 2.98)]
        )
        self.assertEqual(
            pause_music.open_places(rows, pause_music.WIDE, True),
            [(1.3, 1.48), (2.02, 2.98)],
        )

    def test_the_mask_is_open_inside_and_shut_outside(self):
        mask = pause_music.mask_of([(0.1, 0.3)], 1000, 1000)
        self.assertEqual((mask[50], mask[200], mask[400]), (0, 1, 0))
        self.assertLess(mask[103], 1)

    def test_levels_that_move_with_the_band_are_told_from_its_wrong_times(self):
        draw = np.random.default_rng(1)
        band = draw.normal(-30, 6, (9000, 40))
        noise = draw.normal(-60, 3, (9000, 40))
        open_ = np.zeros(9000, bool)
        for start in range(500, 8500, 1000):
            open_[start : start + 200] = True
        under = 10 * np.log10(
            10 ** (noise / 10) + 10 ** ((np.roll(band, 4, 0) - 32) / 10)
        )
        self.assertGreater(pause_music.moves_together(under, band, open_)["score"], 6)
        self.assertEqual(pause_music.moves_together(under, band, open_)["lag_ms"], 40)
        self.assertLess(pause_music.moves_together(noise, band, open_)["score"], 5)

    def test_too_little_is_not_asked(self):
        open_ = np.zeros(500, bool)
        open_[100:140] = True
        self.assertIsNone(
            pause_music.moves_together(np.zeros((500, 40)), np.zeros((500, 40)), open_)
        )


class SheetsTest(unittest.TestCase):
    def test_a_tile_shows_the_same_before_and_after(self):
        start, end = judge_sheets.window({"from": 5.0, "to": 5.01})
        self.assertAlmostEqual(5.0 - start, end - 5.01)
        start, end = judge_sheets.window({"from": 5.0, "to": 9.0})
        self.assertAlmostEqual(end - start, judge_sheets.LONGEST)

    def test_the_first_sheet_holds_every_song(self):
        places = [{"song": "many", "from": at} for at in range(50)] + [
            {"song": song, "from": 0} for song in "abcde"
        ]
        self.assertEqual(
            {place["song"] for place in judge_sheets.spread(places, 1)[:6]},
            {"many", *"abcde"},
        )

    def test_a_stroke_of_the_band_is_a_rise_of_its_level(self):
        level = np.full((400, 3), -30.0)
        level[200:230, 1] = -5
        level[300:310, 2] = -60
        self.assertEqual(judge_sheets.onsets(level), [200])


if __name__ == "__main__":
    unittest.main()
