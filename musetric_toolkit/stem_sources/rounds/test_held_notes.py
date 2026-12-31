import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from musetric_toolkit.stem_sources.rounds import held_notes
from musetric_toolkit.stem_sources.rounds.held_notes import (
    RATE,
    exact_hertz,
    notes_of,
    passage,
    returning,
    straying,
    summed,
)


def note(hertz: float, seconds: float, vibrato: float = 0) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    turns = (
        2
        * np.pi
        * np.cumsum(hertz * 2 ** (vibrato * np.sin(2 * np.pi * 5.5 * at) / 1200))
        / RATE
    )
    return (
        np.minimum(1, np.minimum(at, at[::-1]) / 0.02)
        * sum(np.sin(over * turns) / over for over in range(1, 7))
        / 10
    )


def played(cents: list[float], vibrato: float = 0) -> list[dict[str, float]]:
    return notes_of(
        np.concatenate(
            [
                part
                for off in cents
                for part in (
                    note(440 * 2 ** (off / 1200), 0.8, vibrato),
                    np.zeros(RATE // 5),
                )
            ]
        ),
        0,
    )


class HeldNotesTests(unittest.TestCase):
    def test_a_machine_comes_back_to_its_pitch_and_a_player_near_it(self) -> None:
        machine, times = returning(played([0, 0, 0, 0, 0]))
        self.assertLess(machine, 0.5)
        self.assertEqual(times, 5)
        self.assertGreater(returning(played([-12, 7, 0, 9, -6]))[0], 3)

    def test_high_notes_are_told_apart_finer_than_the_steps_of_the_follower(
        self,
    ) -> None:
        for hertz in (110.0, 440.0, 861.3, 1450.0):
            for off in (-4, -1, 0, 2, 5):
                true = hertz * 2 ** (off / 1200)
                self.assertLess(
                    abs(1200 * np.log2(exact_hertz(note(true, 0.4), hertz) / true)), 0.3
                )

    def test_the_moving_part_is_counted_in_seconds(self) -> None:
        for vibrato, share in ((0, 0.0), (40, 1.0)):
            told = summed(played([0, 200, 400], vibrato))
            self.assertGreater(told["held_s"], 1.5)
            self.assertAlmostEqual(told["moving_s"] / told["held_s"], share)

    def test_half_of_the_time_moves_though_the_middle_stands_still(self) -> None:
        notes = [
            {"at": 0, "seconds": 6, "hertz": 440, "strays": 2},
            {"at": 7, "seconds": 5, "hertz": 440, "strays": 20},
        ]
        self.assertEqual(summed(notes), {"held_s": 11, "moving_s": 5, "middle": 2})

    def test_a_low_sound_neither_counts_as_straying_nor_chooses_the_passage(
        self,
    ) -> None:
        low = [{"at": at, "seconds": 4, "hertz": 90, "strays": 20} for at in (0, 5, 10)]
        lead = [
            {"at": 100, "seconds": 3, "hertz": 300, "strays": 5},
            {"at": 104, "seconds": 2, "hertz": 400, "strays": 9},
            {"at": 107, "seconds": 1, "hertz": 400, "strays": 1},
        ]
        told = {"held_s": 6, "a_little_s": 3, "like_a_singer_s": 2}
        self.assertEqual(straying(low + lead), told)
        self.assertEqual(passage({"seconds": 200, "notes": low + lead}, 20), (97, told))
        self.assertEqual(
            passage({"seconds": 200, "notes": low + lead}, 20, 350)[1]["a_little_s"], 0
        )

    def test_silence_holds_nothing_and_nothing_comes_back(self) -> None:
        self.assertEqual(notes_of(np.zeros(4 * RATE), 0), [])
        self.assertEqual(summed([])["held_s"], 0)
        self.assertIsNone(returning([]))

    def test_the_work_rests_while_memory_is_short_or_the_pause_lies_there(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            pause = pathlib.Path(folder, "pause")
            pause.touch()
            free, slept = iter([12.0, 9.0, 11.0]), []

            def sleep(seconds: float) -> None:
                slept.append(seconds)
                pause.unlink(missing_ok=True)

            with (
                mock.patch.object(held_notes, "free_gib", lambda: next(free)),
                mock.patch.object(held_notes.time, "sleep", sleep),
            ):
                held_notes.wait_for_room(10, pause)
            self.assertEqual(len(slept), 2)


if __name__ == "__main__":
    unittest.main()
