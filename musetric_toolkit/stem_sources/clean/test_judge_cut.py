# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.stem_sources.clean import judge_cut

RATE = 44100
SECONDS = 12
AT = np.arange(SECONDS * RATE) / RATE


def between(first: float, last: float) -> np.ndarray:
    edge = 0.02
    return np.clip(np.minimum(AT - first, last - AT) / edge, 0, 1)


def tone(
    hertz: float, loud: float, first: float = 0.0, last: float = SECONDS
) -> np.ndarray:
    return loud * np.sin(2 * np.pi * hertz * AT) * between(first, last)


def note(hertz: float, loud: float, first: float, last: float) -> np.ndarray:
    return sum(tone(hertz * k, loud / k, first, last) for k in range(1, 7))


def hiss(loud: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, loud, len(AT))


def places(told: dict, kind: str) -> list[dict]:
    return [fault for fault in told["faults"] if fault["kind"] == kind]


class JudgeCut(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.voice = (
            note(220, 0.2, 1, 3.5) + note(262, 0.2, 5, 7) + note(196, 0.2, 9, 11)
        )
        cls.noise = hiss(0.002)
        cls.even = judge_cut.judge(cls.voice + cls.noise, cls.voice, RATE)

    def test_an_even_noise_has_no_fault(self) -> None:
        self.assertEqual(self.even["faults"], [])
        self.assertLess(self.even["amounts"]["over the floor"], judge_cut.FLOOR_ABOVE)
        self.assertLess(self.even["amounts"]["holes"], 14)

    def test_a_lone_line_that_the_recording_does_not_have_is_ringing(self) -> None:
        cleaned = self.voice + tone(3000, 0.0003, 7.8, 8.1)
        told = judge_cut.judge(self.voice + self.noise, cleaned, RATE)
        found = told["worst"]["ringing"]
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], 7.8, delta=0.1)
        self.assertAlmostEqual(found[0]["hertz"][0], 3000, delta=25)

    def test_a_note_that_went_into_the_noise_is_found(self) -> None:
        lost = note(500, 0.002, 7.6, 8.3)
        told = judge_cut.judge(self.voice + self.noise + lost, self.voice, RATE)
        found = told["worst"]["note in the noise"]
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], 7.6, delta=0.15)
        self.assertTrue(any(abs(h - 500) < 25 for h in found[0]["hertz"]))

    def test_a_standing_whine_is_no_note_even_where_only_a_part_of_it_was_cut(
        self,
    ) -> None:
        whine = tone(1022, 0.003) + tone(2044, 0.002)
        left = whine * (1 - between(7.4, 8.6)) * 0.8
        recording = self.voice + self.noise + whine
        told = judge_cut.judge(recording, self.voice + left, RATE)
        self.assertEqual(places(told, "note in the noise"), [])

    def test_a_whine_that_comes_back_in_the_cleaned_sound_is_found(self) -> None:
        whine = tone(1000, 0.003)
        recording = self.voice + self.noise + whine
        left = whine * (0.003 + 0.3 * between(7.4, 8.0))
        told = judge_cut.judge(recording, self.voice + left, RATE)
        found = told["worst"]["standing line that moves"]
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], 7.4, delta=0.15)
        self.assertEqual(found[0]["hertz"], [1001])
        steady = judge_cut.judge(recording, self.voice + 0.1 * whine, RATE)
        self.assertEqual(places(steady, "standing line that moves"), [])

    def test_a_hum_that_stays_only_beside_a_note_is_found(self) -> None:
        hum = tone(118, 0.003)
        recording = self.voice + self.noise + hum
        told = judge_cut.judge(
            recording, self.voice + 0.2 * hum * between(4.6, 7.4), RATE
        )
        found = told["worst"]["hum left beside a note"]
        self.assertTrue(found)
        self.assertGreater(found[0]["start"], 4.4)
        self.assertLess(found[-1]["end"], 7.6)
        self.assertAlmostEqual(found[0]["size"], 20, delta=5)
        self.assertAlmostEqual(found[0]["hertz"][0], 118, delta=6)

    def test_a_hum_left_everywhere_or_a_low_voice_is_no_hum_beside_a_note(self) -> None:
        hum = tone(118, 0.003)
        recording = self.voice + self.noise + hum
        everywhere = judge_cut.judge(recording, self.voice + 0.2 * hum, RATE)
        self.assertEqual(places(everywhere, "hum left beside a note"), [])
        low = tone(130, 0.0006, 4.6, 7.4)
        voiced = judge_cut.judge(recording + low, self.voice + low, RATE)
        self.assertEqual(places(voiced, "hum left beside a note"), [])

    def test_a_whine_that_swells_under_the_voice_is_found(self) -> None:
        whine = tone(532, 0.001)
        recording = self.voice + self.noise + whine
        told = judge_cut.judge(
            recording, self.voice - 0.8 * whine * between(5.4, 6.6), RATE
        )
        found = told["worst"]["hum swells under the voice"]
        self.assertTrue(found)
        self.assertAlmostEqual(found[0]["start"], 5.4, delta=0.25)
        self.assertAlmostEqual(found[0]["end"], 6.6, delta=0.25)
        self.assertAlmostEqual(found[0]["hertz"][0], 532, delta=6)
        self.assertAlmostEqual(found[0]["size"], 5, delta=1.5)
        even = judge_cut.judge(recording, self.voice, RATE)
        self.assertEqual(places(even, "hum swells under the voice"), [])

    def test_a_whine_that_grows_in_the_recording_itself_does_not_swell(self) -> None:
        whine = tone(532, 0.001) * (1 + 0.8 * between(4.0, 8.0))
        told = judge_cut.judge(self.voice + self.noise + whine, self.voice, RATE)
        self.assertEqual(places(told, "hum swells under the voice"), [])

    def test_lines_of_its_family_tell_how_a_hidden_whine_drifts(self) -> None:
        grows = 1 + 0.8 * between(5.2, 6.8)
        hidden, beside = tone(786, 0.001), tone(1000, 0.001) + tone(1500, 0.001)
        drifts = self.voice + self.noise + (hidden + beside) * grows
        told = judge_cut.judge(drifts, self.voice, RATE)
        self.assertEqual(places(told, "hum swells under the voice"), [])
        self.assertEqual(told[judge_cut.SWELL_UNSURE], [])
        steady = self.voice + self.noise + hidden * grows + beside
        found = judge_cut.judge(steady, self.voice, RATE)["worst"][
            "hum swells under the voice"
        ]
        self.assertTrue(found)
        self.assertAlmostEqual(found[0]["hertz"][0], 786, delta=6)

    def test_a_hidden_whine_with_nothing_beside_it_is_said_to_be_open(self) -> None:
        voice = note(262, 0.2, 2, 10)
        whine = tone(786, 0.001) * (1 + 0.8 * between(4.5, 7.5))
        told = judge_cut.judge(voice + self.noise + whine, voice, RATE)
        found = told[judge_cut.SWELL_UNSURE]
        self.assertTrue(found)
        self.assertAlmostEqual(found[0]["hertz"][0], 786, delta=6)
        self.assertEqual(places(told, "hum swells under the voice"), [])

    def test_a_swelling_hum_is_not_known_without_a_rest(self) -> None:
        voice = note(220, 0.2, 0, SECONDS)
        told = judge_cut.judge(voice + self.noise + tone(532, 0.001), voice, RATE)
        self.assertIsNone(told["amounts"]["hum swells under the voice"])

    def test_more_rumble_refuses_a_cut_and_a_swelling_hum_does_not(self) -> None:
        def told(**better: str) -> dict:
            return {
                "better": {kind: "alike" for kind in judge_cut.ALIKE} | better,
                "otherwise": {name: [] for name in judge_cut.OTHERWISE},
                "cleaned": {"amounts": {"noise turns into a tone": 0.0}},
            }

        self.assertTrue(judge_cut.passes(told()))
        self.assertFalse(
            judge_cut.passes(told(**{"rumble left below the notes": "old"}))
        )
        self.assertTrue(
            judge_cut.passes(told(**{"rumble left below the notes": "not known"}))
        )
        self.assertTrue(judge_cut.passes(told(**{"hum swells under the voice": "old"})))

    def test_a_line_that_glides_is_found(self) -> None:
        turning = 2 * np.pi * np.cumsum(7000 + 2500 * (AT - 7.6)) / RATE
        lost = 0.0012 * np.sin(turning) * between(7.6, 8.3)
        told = judge_cut.judge(self.voice + self.noise + lost, self.voice, RATE)
        found = told["worst"]["gliding line in the noise"]
        self.assertTrue(found)
        self.assertAlmostEqual(found[0]["start"], 7.6, delta=0.2)

    def test_breaths_in_every_rest_lie_over_the_quietest_place(self) -> None:
        breath = hiss(0.02, 1) * (between(3.6, 4.8) + between(7.1, 8.8))
        told = judge_cut.judge(self.voice + self.noise + breath, self.voice, RATE)
        self.assertGreater(told["amounts"]["over the floor"], 15)
        starts = [fault["start"] for fault in told["worst"]["over the floor"]]
        self.assertTrue(any(abs(start - 3.6) < 0.2 for start in starts))

    def test_a_gate_is_not_the_quietest_place(self) -> None:
        gate = 1 - 0.99 * between(8.0, 8.4)
        told = judge_cut.judge(self.voice + self.noise * gate, self.voice, RATE)
        self.assertLess(told["amounts"]["over the floor"], judge_cut.FLOOR_ABOVE)

    def test_a_noise_that_grows_with_the_voice_is_told(self) -> None:
        sung = between(1, 3.5) + between(5, 7) + between(9, 11)
        told = judge_cut.judge(self.voice + self.noise * (1 + sung), self.voice, RATE)
        self.assertTrue(places(told, "noise follows the voice"))
        self.assertAlmostEqual(told["amounts"]["noise follows the voice"], 6, delta=1)

    def test_the_cut_without_the_note_in_its_noise_is_the_better_one(self) -> None:
        lost = note(500, 0.002, 7.6, 8.3)
        recording = self.voice + self.noise + lost
        old = judge_cut.judge(recording, self.voice, RATE)
        new = judge_cut.judge(recording, self.voice + lost, RATE)
        better = judge_cut.compare(old, new)
        self.assertEqual(better["note in the noise"], "new")
        self.assertEqual(better["ringing"], "alike")

    def test_a_tone_in_a_hollow_of_the_noise_under_a_note_is_found(self) -> None:
        held = between(9.6, 10.4)
        window = np.fft.rfft(self.noise)
        hertz = np.fft.rfftfreq(len(AT), 1 / RATE)
        around = np.fft.irfft(window * ((hertz > 300) & (hertz < 500)), len(AT))
        noise = self.noise - 0.7 * held * around + tone(392, 0.0003, 9.6, 10.4)
        told = judge_cut.judge(self.voice + noise, self.voice, RATE)
        found = places(told, "noise turns into a tone")
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], 9.6, delta=0.35)
        self.assertAlmostEqual(found[0]["hertz"][0], 392, delta=4)

    def test_a_hum_under_the_notes_is_no_tone_of_the_noise(self) -> None:
        hum = tone(180, 0.003)
        told = judge_cut.judge(self.voice + self.noise + hum, self.voice, RATE)
        self.assertEqual(places(told, "noise turns into a tone"), [])

    def test_a_rumble_that_stays_below_the_notes_is_found(self) -> None:
        hertz = np.fft.rfftfreq(len(AT), 1 / RATE)
        rumble = 5 * np.fft.irfft(np.fft.rfft(self.noise) * (hertz < 90), len(AT))
        sung = between(1, 3.5) + between(5, 7) + between(9, 11)
        recording = self.voice + self.noise + rumble
        clean = judge_cut.judge(recording, self.voice, RATE)
        self.assertEqual(clean["amounts"]["rumble left below the notes"], 0)
        told = judge_cut.judge(recording, self.voice + 0.2 * rumble * sung, RATE)
        self.assertGreater(told["amounts"]["rumble left below the notes"], 2)
        for fault in places(told, "rumble left below the notes"):
            self.assertAlmostEqual(fault["size"], 14, delta=4)
            self.assertLess(fault["hertz"][1], 135)
        better = judge_cut.compare(clean, told)
        self.assertEqual(better["rumble left below the notes"], "old")

    def test_a_stroke_below_the_notes_is_no_rumble(self) -> None:
        stroke = sum(tone(60, 0.05, at, at + 0.06) for at in (1.8, 2.6, 5.9, 9.8))
        recording = self.voice + self.noise + stroke
        told = judge_cut.judge(recording, self.voice + stroke, RATE)
        self.assertEqual(places(told, "rumble left below the notes"), [])

    def test_what_the_new_cut_leaves_is_told_as_room_or_as_a_sound(self) -> None:
        breath = hiss(0.02, 1) * between(7.6, 8.2)
        recording = self.voice + self.noise + breath
        haze = self.noise * between(3.9, 4.5)
        told = judge_cut.otherwise(
            recording, self.voice, self.voice + breath + haze, RATE
        )
        self.assertTrue(told["room noise is back"] and told["a sound is back"])
        self.assertTrue(
            all(f.start > 3.8 and f.end < 4.6 for f in told["room noise is back"])
        )
        self.assertTrue(
            all(f.start > 7.5 and f.end < 8.3 for f in told["a sound is back"])
        )
        self.assertEqual(told["a sound is gone"] + told["taken beside a sound"], [])

    def test_what_the_new_cut_takes_is_told_the_same_way(self) -> None:
        breath = hiss(0.02, 1) * between(7.6, 8.2)
        recording = self.voice + self.noise + breath
        haze = self.noise * between(3.9, 4.5)
        told = judge_cut.otherwise(
            recording, self.voice + breath + haze, self.voice, RATE
        )
        self.assertTrue(told["room noise is gone"] and told["a sound is gone"])
        self.assertTrue(
            all(f.start > 7.5 and f.end < 8.3 for f in told["a sound is gone"])
        )
        self.assertEqual(told["a sound is back"] + told["room noise is back"], [])

    def test_a_low_part_lost_beside_a_clear_sound_is_not_called_room(self) -> None:
        knock = hiss(0.03, 2) * between(7.9, 8.1)
        hertz = np.fft.rfftfreq(len(AT), 1 / RATE)
        high = np.fft.irfft(np.fft.rfft(knock) * (hertz > 200), len(AT))
        low = np.fft.irfft(
            np.fft.rfft(self.noise * between(7.9, 8.1)) * (hertz < 140), len(AT)
        )
        recording = self.voice + self.noise + high
        told = judge_cut.otherwise(
            recording, self.voice + high + low, self.voice + high, RATE
        )
        self.assertTrue(told["taken beside a sound"])
        self.assertEqual(told["a sound is gone"] + told["room noise is gone"], [])

    def test_digital_silence_is_neither_a_floor_nor_a_note(self) -> None:
        open_part = 1 - np.round(between(7.5, 8.5))
        recording = (self.voice + self.noise) * open_part
        told = judge_cut.judge(recording, self.voice * open_part, RATE)
        self.assertEqual(told["faults"], [])

    def test_a_silent_track_has_nothing_to_judge(self) -> None:
        silent = np.zeros(2 * RATE)
        told = judge_cut.judge(silent, silent, RATE)
        self.assertEqual(told["faults"], [])
        self.assertIsNone(told["amounts"]["over the floor"])


if __name__ == "__main__":
    unittest.main()
