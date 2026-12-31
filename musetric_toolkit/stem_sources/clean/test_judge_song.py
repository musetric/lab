# ruff: noqa: PLR2004
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from musetric_toolkit.stem_sources.clean import judge_song

RATE = 44100
SECONDS = 52
AT = np.arange(SECONDS * RATE) / RATE


def between(first: float, last: float) -> np.ndarray:
    edge = 0.02
    return np.clip(np.minimum(AT - first, last - AT) / edge, 0, 1)


def note(hertz: float, first: float, last: float) -> np.ndarray:
    waves = sum(np.sin(2 * np.pi * hertz * k * AT) / k for k in range(1, 7))
    return 0.2 * waves * between(first, last)


class JudgeSong(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.voice = sum(note(200 + 9 * k, 4 * k + 1, 4 * k + 3) for k in range(12))
        cls.noise = np.random.default_rng(0).normal(0, 0.002, len(AT))
        cls.recording = cls.voice + cls.noise
        cls.even = judge_song.judge_song(cls.recording, cls.voice, RATE)
        taken = cls.noise * (1 - 0.7 * between(26, 38))
        taken *= 1 - between(-1, 0.4)
        taken += 0.05 * cls.voice * between(17, 19)
        at = round(42.0 * RATE)
        taken[at] += 0.1
        cls.told = judge_song.judge_song(cls.recording, cls.recording - taken, RATE)

    def near(self, kind: str, seconds: float, reach: float = 0.3) -> list[dict]:
        found = [f for f in self.told["faults"] if f["kind"] == kind]
        return [f for f in found if f["start"] - reach < seconds < f["end"] + reach]

    def test_an_even_noise_has_no_fault_in_a_whole_song(self) -> None:
        self.assertEqual(self.even["faults"], [])
        self.assertEqual(len(self.even["passages"]), 2)
        self.assertTrue(
            all(not passage["not known"] for passage in self.even["passages"])
        )

    def test_a_block_that_is_cut_less_is_found_at_both_joints(self) -> None:
        self.assertTrue(self.near("noise jumps", 26))
        self.assertTrue(self.near("noise jumps", 38))
        self.assertTrue(self.near("noise left in a rest", 27.5))
        self.assertTrue(self.near("noise missing under the voice", 30))

    def whole(self, taken: np.ndarray) -> list[judge_song.Fault]:
        return judge_song.along_the_song(
            self.recording, self.recording - taken, RATE, 0.0
        )[0]

    def test_a_block_cut_by_3_db_is_found_at_both_joints(self) -> None:
        found = self.whole(self.noise * (1 - 0.29 * between(26, 38)))
        joints = [fault.start for fault in found if fault.kind == "noise jumps"]
        self.assertEqual(len(joints), 2)
        self.assertAlmostEqual(joints[0], 26, delta=0.4)
        self.assertAlmostEqual(joints[1], 38, delta=0.4)

    def test_a_block_that_leaves_more_than_the_rest_of_the_song_is_found(self) -> None:
        left = 0.03 + 0.17 * between(26, 38)
        found = self.whole(self.noise * (1 - left))
        self.assertEqual(
            {fault.kind for fault in found}, {"cut less deep than elsewhere"}
        )
        self.assertLess(abs(min(fault.start for fault in found) - 27), 0.3)
        self.assertLess(abs(max(fault.end for fault in found) - 37), 0.3)
        self.assertEqual(self.whole(0.97 * self.noise), [])

    def test_a_first_moment_without_a_cut_is_named_at_the_end_of_the_file(self) -> None:
        self.assertTrue(self.near("noise left in a rest", 0.2))
        self.assertTrue(any(fault["start"] < 0.4 for fault in self.told["ends"]))

    def test_a_voice_that_leaks_is_named_at_its_time_in_the_song(self) -> None:
        self.assertTrue(self.near("noise louder under the voice", 18))
        self.assertFalse(self.near("noise louder under the voice", 10))

    def test_a_knock_of_the_recording_is_no_jump_of_the_noise(self) -> None:
        knock = (
            0.3 * np.random.default_rng(1).normal(0, 1, len(AT)) * between(18.0, 18.09)
        )
        found = judge_song.along_the_song(
            self.recording + knock, self.voice, RATE, 0.0
        )[0]
        self.assertNotIn("noise jumps", {fault.kind for fault in found})

    def test_a_short_gap_of_the_noise_is_found_beside_the_voice_and_in_a_rest(
        self,
    ) -> None:
        for at in (18.0, 24.0):
            open_ = (at > AT) | (at + 0.05 < AT)
            found = [
                f
                for f in self.whole(self.noise * open_)
                if f.kind == "gap in the noise"
            ]
            self.assertEqual(len(found), 1)
            self.assertAlmostEqual(found[0].start, at, delta=0.02)
            kept = judge_song.along_the_song(
                self.voice + self.noise * open_, self.voice, RATE, 0.0
            )[0]
            if at == 24.0:
                self.assertNotIn("gap in the noise", {fault.kind for fault in kept})

    def test_a_click_of_the_cut_is_found_and_one_of_the_recording_is_not(self) -> None:
        self.assertTrue(self.near("click in the noise", 42, 0.02))
        knock = np.zeros(len(AT))
        knock[round(40.0 * RATE)] = 0.1
        told = judge_song.clicks(self.recording + knock, self.voice, RATE, 0.0)
        self.assertEqual(told, [])

    def test_a_sound_in_a_muted_place_is_found(self) -> None:
        mute = 1 - (between(7.2, 8.8) > 0)
        recording = self.recording * mute
        smeared = self.voice + 0.001 * np.sin(2 * np.pi * 300 * AT) * between(7.5, 8)
        told = judge_song.in_muted(recording, smeared, RATE, 0.0)
        self.assertEqual(len(told), 1)
        self.assertAlmostEqual(told[0].start, 7.5, delta=0.05)
        self.assertEqual(judge_song.in_muted(recording, recording, RATE, 0.0), [])

    def test_a_fault_that_only_the_sides_hold_is_named_there(self) -> None:
        length = 14 * RATE
        other = np.random.default_rng(1).normal(0, 0.002, length)
        middle, still = self.recording[:length], self.voice[:length]
        left = other * between(8.2, 8.8)[:length]
        with tempfile.TemporaryDirectory() as folder:
            recording, cleaned = (
                Path(folder) / "recording.wav",
                Path(folder) / "cleaned.wav",
            )
            both = np.stack([middle + other, middle - other], 1)
            sf.write(recording, both, RATE, subtype="FLOAT")
            sf.write(
                cleaned,
                np.stack([still + left, still - left], 1),
                RATE,
                subtype="FLOAT",
            )
            told = judge_song.judge_stem(recording, cleaned)
        self.assertEqual(told["middle"]["faults"], [])
        found = [
            f["start"]
            for f in told["sides"]["faults"]
            if f["kind"] == "noise left in a rest"
        ]
        self.assertTrue(any(abs(start - 8.2) < 0.2 for start in found))


if __name__ == "__main__":
    unittest.main()
