# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import second_pitch


class SecondPitchTest(unittest.TestCase):
    def test_a_place_needs_enough_frames_with_another_pitch(self) -> None:
        clear, faint = (
            second_pitch.second_voice.CLEAR_DB + 1,
            second_pitch.second_voice.CLEAR_DB - 1,
        )
        sung = [
            (0.1 * step, clear if 40 <= step < 50 else faint, 4.0)
            for step in range(100)
        ]
        few = [(20.1, clear, 4.0), (20.2, clear, 4.0)]
        found = second_pitch.with_another(np.array(sung + few))
        self.assertEqual(
            [(place["from"], place["to"], place["share"]) for place in found["places"]],
            [(4.0, 6.0, 0.5)],
        )
        self.assertAlmostEqual(found["share"], 12 / 102, places=3)

    def test_a_track_without_a_voice_gives_nothing(self) -> None:
        self.assertEqual(
            second_pitch.with_another(np.array([])), {"share": 0.0, "places": []}
        )


if __name__ == "__main__":
    unittest.main()
