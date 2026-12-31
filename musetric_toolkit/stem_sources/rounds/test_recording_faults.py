import unittest

import numpy as np

from musetric_toolkit.stem_sources.rounds import recording_faults

RATE = recording_faults.noise.RATE


def held_note(seconds: float = 6) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    return (
        0.2
        * np.sin(2 * np.pi * 220 * at)
        * np.interp(at, [0, 0.2, seconds - 0.3, seconds], [0, 1, 1, 0])
    ).astype(np.float32)


class RecordingFaultsTest(unittest.TestCase):
    def test_a_note_that_fades_out_has_no_fault(self) -> None:
        voice = np.concatenate([held_note(), np.zeros(2 * RATE, np.float32)])
        found = recording_faults.faults(voice)
        self.assertEqual((found["abrupt_ends"], found["jumps"]), ([], []))

    def test_a_note_cut_into_silence_is_an_abrupt_end(self) -> None:
        voice = np.concatenate([held_note(), np.zeros(2 * RATE, np.float32)])
        voice[3 * RATE :] = 0
        found = recording_faults.faults(voice)["abrupt_ends"]
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0], 3, delta=0.02)

    def test_a_step_inside_a_note_is_a_jump(self) -> None:
        voice = held_note()
        voice[3 * RATE :] = -voice[3 * RATE :]
        voice[3 * RATE :] += 0.15 * np.exp(
            -np.arange(len(voice) - 3 * RATE) / 2000
        ).astype(np.float32)
        self.assertEqual(
            [round(at) for at in recording_faults.faults(voice)["jumps"]], [3]
        )

    def test_pauses_that_are_cut_to_nothing_are_told(self) -> None:
        voice = np.concatenate([held_note(), np.zeros(4 * RATE, np.float32)])
        self.assertGreater(recording_faults.faults(voice)["muted_share"], 0.8)

    def test_a_silent_track_has_no_answer(self) -> None:
        self.assertIsNone(recording_faults.faults(np.zeros(RATE, np.float32)))


if __name__ == "__main__":
    unittest.main()
