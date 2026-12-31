import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean import notes_in_pauses as tool


def still(seconds: float) -> np.ndarray:
    return 0.001 * np.random.default_rng(3).standard_normal(
        round(seconds * tool.RATE)
    ).astype(np.float32)


def tone(
    seconds: float, hertz: float, first: float, last: float, loud: float = 0.0006
) -> np.ndarray:
    at = np.arange(round(seconds * tool.RATE)) / tool.RATE
    return (
        loud * np.sin(2 * np.pi * hertz * at) * ((at > first) & (at < last))
    ).astype(np.float32)


class NotesInPauses(unittest.TestCase):
    def test_noise_alone_holds_no_note(self) -> None:
        self.assertEqual(tool.notes(still(60), [(0, 60)]), [])

    def test_a_note_that_begins_and_ends_is_found_in_its_place(self) -> None:
        found = tool.notes(still(30) + tone(30, 665, 10, 13), [(0, 30)])
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["hertz"], 665, delta=4)
        self.assertLess(abs(found[0]["from"] - 10), 0.6)
        self.assertLess(abs(found[0]["to"] - 13), 0.6)

    def test_a_line_that_stands_in_all_pauses_is_no_note(self) -> None:
        self.assertEqual(tool.notes(still(30) + tone(30, 3333, 0, 30), [(0, 30)]), [])

    def test_a_loud_phrase_after_the_pause_does_not_reach_into_it(self) -> None:
        self.assertEqual(
            tool.notes(still(30) + tone(30, 440, 20, 30, 0.3), [(0, 20)]), []
        )

    def test_a_note_under_the_singing_is_not_asked(self) -> None:
        self.assertEqual(
            tool.notes(still(30) + tone(30, 665, 10, 13), [(0, 9), (14, 30)]), []
        )


if __name__ == "__main__":
    unittest.main()
