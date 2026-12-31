import unittest

import numpy as np

from musetric_toolkit.stem_sources.eyes import close_up, pauses


def track(*parts: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    level = np.concatenate(
        [
            np.full((frames, len(pauses.CENTRES)), loud - 17.0)
            for frames, loud, _, _ in parts
        ]
    )
    return (
        level,
        *(
            np.concatenate([np.full(part[0], part[place]) for part in parts])
            for place in (2, 3)
        ),
        np.zeros((sum(part[0] for part in parts), 5)),
    )


class CutTest(unittest.TestCase):
    def test_singing_needs_a_pitch_and_a_level_together(self):
        level, hz, periodic, lined = track(
            (50, 0, 200, 0.9), (50, 0, 0, 0.0), (50, -50, 200, 0.9), (50, 0, 200, 0.3)
        )
        self.assertEqual(
            pauses.runs(pauses.sung(level, hz, periodic, lined)).tolist(), [[0, 50]]
        )

    def test_a_moment_of_pitch_is_no_singing(self):
        level, hz, periodic, lined = track(
            (100, -60, 0, 0), (4, 0, 200, 0.9), (100, -60, 0, 0)
        )
        self.assertFalse(pauses.sung(level, hz, periodic, lined).any())

    def test_a_chord_is_singing_though_it_has_no_single_pitch(self):
        level, hz, periodic, lined = track(
            (50, -5, 0, 0), (50, -60, 0, 0), (50, -40, 0, 0)
        )
        lined[:50, 2] = lined[100:, 2] = 0.9
        self.assertEqual(
            pauses.runs(pauses.sung(level, hz, periodic, lined)).tolist(), [[0, 50]]
        )

    def test_a_pause_is_long_enough_and_holds_no_digital_silence(self):
        singing, muted = np.zeros(300, bool), np.zeros(300, bool)
        singing[100:120] = singing[140:200] = True
        muted[250:280] = True
        self.assertEqual(pauses.cut(singing, muted), [(0, 100), (200, 250)])


class ViewTest(unittest.TestCase):
    def test_a_short_pause_is_shown_with_what_lies_beside_it(self):
        self.assertEqual(close_up.view(10.0, 11.0), (9.7, 11.3))

    def test_a_long_pause_is_shown_in_part_and_never_before_the_beginning(self):
        self.assertEqual(close_up.view(0.0, 60.0, at=0.0), (0.0, 4.0))
        start, end = close_up.view(10.0, 70.0, at=1.0)
        self.assertAlmostEqual(end, 70.3)
        self.assertAlmostEqual(end - start, close_up.LONGEST)


if __name__ == "__main__":
    unittest.main()
