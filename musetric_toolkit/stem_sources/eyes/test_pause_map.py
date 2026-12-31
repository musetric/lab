# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.eyes import (
    pause_calm,
    pause_clock,
    pause_kinds,
    pause_pieces,
    pause_quiz,
    pause_strokes,
)

FLOOR = np.full(7, -60.0)


def wide(*parts: tuple[int, float]) -> np.ndarray:
    return np.concatenate([np.full((frames, 7), level) for frames, level in parts])


def piece(  # noqa: PLR0913
    first: float,
    last: float,
    kind: str,
    sure: float = 0.9,
    pause: int = 0,
    whole: tuple = (0.0, 4.0),
) -> dict:
    return {
        "from": first,
        "to": last,
        "kind": kind,
        "sure": sure,
        "pause": pause,
        "in": list(whole),
    }


class PiecesTest(unittest.TestCase):
    def test_a_pause_falls_apart_where_the_level_changes(self):
        level = wide((40, -60), (30, -30), (50, -60))
        found = pause_pieces.pieces_in(level, FLOOR, 0, len(level))
        self.assertEqual(len(found), 3)
        self.assertLessEqual(abs(found[1][0] - 40), 2)
        self.assertLessEqual(abs(found[1][1] - 70), 2)

    def test_an_even_level_stays_whole(self):
        self.assertEqual(
            pause_pieces.pieces_in(wide((200, -60)), FLOOR, 0, 200), [(0, 200)]
        )

    def test_the_floor_of_a_short_pause_comes_from_its_neighbours(self):
        level = wide((100, -30), (400, -60))
        floor = pause_pieces.floors(level, [(0, 100), (100, 500)], np.zeros(500, bool))
        self.assertTrue((floor[0] < -40).all())
        self.assertTrue((abs(floor[1] + 60) < 0.1).all())

    def test_a_stroke_is_short_and_a_step_is_none(self):
        strokes = np.full((800, 3), -70.0)
        strokes[400:402, 2] = -40
        strokes[600:, 0] = -40
        found = pause_pieces.short_strokes(strokes, 0, 200)
        self.assertEqual(
            [(row["band"], round(row["at"], 2)) for row in found], [(2, 1.0)]
        )


class NamesTest(unittest.TestCase):
    def test_a_short_doubtful_piece_takes_the_name_on_both_sides(self):
        rows = [
            piece(0, 1, "steady"),
            piece(1, 1.04, "breath", 0.4),
            piece(1.04, 2, "steady"),
        ]
        self.assertEqual(
            [row["kind"] for row in pause_kinds.settled(rows)], ["steady"] * 3
        )

    def test_what_is_hardly_known_is_called_unknown(self):
        rows = [piece(0, 1, "steady"), piece(1, 2, "breath", 0.3), piece(2, 3, "tail")]
        self.assertEqual(
            [row["kind"] for row in pause_kinds.settled(rows)],
            ["steady", "unknown", "tail"],
        )

    def test_pieces_of_two_pauses_are_never_joined(self):
        rows = [
            piece(0, 1, "steady"),
            piece(1, 2, "steady"),
            piece(5, 6, "steady", pause=1),
        ]
        self.assertEqual([len(group) for group in pause_kinds.joined(rows)], [2, 1])

    def test_a_piece_knows_its_neighbours_only_within_its_pause(self):
        names = list(pause_kinds.NEAR)
        told = np.arange(4)[:, None] * np.ones((4, len(names)))
        out = pause_kinds.beside(told, names, np.array([0, 0, 1, 1]))
        before, after = out[:, 2 * len(names)], out[:, 3 * len(names)]
        self.assertEqual(
            before.tolist(), [pause_kinds.NOTHING, 0, pause_kinds.NOTHING, 2]
        )
        self.assertEqual(
            after.tolist(), [1, pause_kinds.NOTHING, 3, pause_kinds.NOTHING]
        )


class CalmTest(unittest.TestCase):
    def test_a_stroke_and_a_swell_cut_a_calm_stretch(self):
        level = wide((100, -60), (30, -40), (100, -60))
        runs = pause_calm.quiet_runs(
            level, FLOOR, [{"at": 0.5, "over": 20}], 0, len(level)
        )
        self.assertEqual(len(runs), 3)
        self.assertLess(runs[0][1], 50)
        self.assertGreater(runs[1][0], 50)
        self.assertLess(runs[1][1], 100)
        self.assertGreater(runs[2][0], 130)

    def test_a_fall_a_line_and_an_empty_file_are_no_noise(self):
        falling = np.linspace(-50, -58, 60)[:, None] * np.ones((1, 7))
        plain, lines = np.zeros((60, 5)), np.zeros((60, 5))
        lines[:, 2] = 0.8
        self.assertEqual(pause_calm.why_not(falling, plain, 0, 60), "climbs or falls")
        self.assertEqual(pause_calm.why_not(wide((60, -60)), lines, 0, 60), "lines")
        self.assertEqual(
            pause_calm.why_not(wide((60, -95)), plain, 0, 60), "made by the file"
        )
        self.assertIsNone(pause_calm.why_not(wide((60, -60)), plain, 0, 60))


class StrokesTest(unittest.TestCase):
    def named(
        self,
        at: float,
        over: list[float],
        rows: list[dict],
        behind: float = 0.0,
        near: int = 1,
    ) -> str:
        stroke = {
            "at": at,
            "over": over,
            "behind": behind,
            "away": pause_strokes.away_from_words(at, rows),
        }
        return pause_strokes.kind_of(stroke, rows, np.zeros(500, bool), near)

    def test_the_same_stroke_in_two_bands_is_one(self):
        rows = [
            {"at": 1.0, "long": 0.003, "over": 20.0, "band": 2},
            {"at": 1.005, "long": 0.005, "over": 15.0, "band": 0},
            {"at": 1.2, "long": 0.003, "over": 13.0, "band": 1},
        ]
        self.assertEqual(
            [row["over"] for row in pause_strokes.gathered(rows)],
            [[15.0, 0.0, 20.0], [0.0, 13.0, 0.0]],
        )

    def test_a_stroke_is_free_only_far_from_words_and_breath(self):
        rows = [
            piece(0, 1.8, "steady"),
            piece(1.8, 2.4, "breath"),
            piece(2.4, 4, "steady"),
        ]
        self.assertEqual(self.named(1.0, [0, 0, 25], rows), "click")
        self.assertEqual(self.named(1.0, [15, 0, 0], rows), "knock")
        self.assertEqual(self.named(1.75, [0, 0, 25], rows), "lips in a breath")
        self.assertEqual(self.named(0.1, [0, 0, 25], rows, behind=15), "of a word")
        self.assertEqual(self.named(0.1, [0, 0, 25], rows), "click by a word")
        self.assertEqual(self.named(3.0, [0, 0, 15], rows), "faint")
        self.assertEqual(self.named(3.0, [0, 0, 25], rows, near=6), "rustle")


class ClockTest(unittest.TestCase):
    def test_strokes_of_a_clock_are_told_from_strokes_at_random(self):
        draw = np.random.default_rng(5)
        starts, group = np.arange(0, 200, 10.0), np.repeat(np.arange(20), 4)
        ticks = np.concatenate(
            [np.ceil(start / 0.6) * 0.6 + 0.6 * np.arange(4) for start in starts]
        )
        period, strength, chance = pause_clock.own_clock(ticks, group)
        self.assertAlmostEqual(0.6 / period, max(1, round(0.6 / period)), delta=0.01)
        self.assertGreater(strength / chance, pause_clock.KEEPS_A_CLOCK)
        loose = np.sort(
            np.concatenate([start + draw.uniform(0, 4, 4) for start in starts])
        )
        _, strength, chance = pause_clock.own_clock(loose, group)
        self.assertLess(strength / chance, pause_clock.KEEPS_A_CLOCK)

    def test_a_beat_fits_its_multiples_and_nothing_else(self):
        self.assertTrue(pause_clock.same_beat(1.2, [0.3]))
        self.assertTrue(pause_clock.same_beat(0.3, [1.2]))
        self.assertFalse(pause_clock.same_beat(0.547, [0.5504]))


class QuizTest(unittest.TestCase):
    def test_a_short_piece_is_shown_with_its_surroundings(self):
        start, end = pause_quiz.around({"from": 5.0, "to": 5.1})
        self.assertAlmostEqual(end - start, pause_quiz.LEAST)
        start, end = pause_quiz.around({"from": 0.1, "to": 9.0})
        self.assertEqual((start, end), (0.0, pause_quiz.MOST))


if __name__ == "__main__":
    unittest.main()
