# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.tuning import (
    FINER,
    HARD,
    LIKE_A_VOICE,
    RATE,
    SOFT,
    TURNED_ROUND,
    cents_of,
    cut_up,
    laid_again,
    line_of,
    movement,
    nearest,
    notes_held,
    on_notes,
    read_along,
    resampled,
    sings_a_line,
    tuned,
)

MELODY = (0, 200, 400, 700, 900)
FROM_LOWEST = 2400


def voice(cents: np.ndarray) -> np.ndarray:
    turns = 2 * np.pi * np.cumsum(220 * 2 ** (cents / 1200)) / RATE
    mono = sum(np.sin(times * turns) / times for times in range(1, 20)) * 0.05
    return np.stack((mono, mono))


def melody(off: float, vibrato: float, second: float = 1.0) -> np.ndarray:
    at = np.arange(int(second * RATE)) / RATE
    return np.concatenate(
        [note + off + vibrato * np.sin(2 * np.pi * 5.5 * at) for note in MELODY]
    )


def line(wave: np.ndarray) -> np.ndarray:
    fine = resampled(wave.mean(0), wave.shape[1] * FINER)
    return np.concatenate(
        [cents_of(run) for run in cut_up(fine, line_of(wave.mean(0))) if run.voiced]
    )


def spread(wave: np.ndarray) -> float:
    cents = line(wave)
    return float(np.std(cents - nearest(cents, FROM_LOWEST + np.array(MELODY))))


class TuningTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.wave = voice(melody(0, 40))
        cls.made, cls.scale = tuned(cls.wave)

    def test_without_a_shift_the_voice_comes_back(self) -> None:
        noisy = self.wave + 0.01 * np.random.default_rng(0).standard_normal(
            self.wave.shape
        )
        noisy[:, RATE : 2 * RATE] = 0.01 * np.random.default_rng(1).standard_normal(
            (2, RATE)
        )
        fine = resampled(noisy, noisy.shape[1] * FINER)
        cut = cut_up(fine.mean(0), line_of(noisy.mean(0)))
        again = resampled(
            laid_again(fine, cut, [np.zeros(len(run.marks)) for run in cut]),
            noisy.shape[1],
        )
        self.assertGreater(sum(run.voiced for run in cut), 1)
        self.assertLess(
            np.square(again - noisy).mean(), 1e-06 * np.square(noisy).mean()
        )

    def test_hard_takes_the_vibrato_away_soft_keeps_it_and_the_other_way_round_doubles_it(  # noqa: E501
        self,
    ) -> None:
        own = spread(self.wave)
        self.assertAlmostEqual(own, 40 / 2**0.5, delta=4)
        self.assertLess(spread(self.made[HARD]), 0.25 * own)
        self.assertAlmostEqual(spread(self.made[SOFT]) / own, 1, delta=0.12)
        self.assertAlmostEqual(spread(self.made[TURNED_ROUND]) / own, 2, delta=0.25)

    def test_hard_stands_on_the_notes_and_the_voice_did_not(self) -> None:
        self.assertGreater(on_notes(self.made[HARD], self.scale), 0.9)
        self.assertLess(on_notes(self.wave, self.scale), 0.4)

    def test_a_voice_between_the_notes_is_brought_to_them_as_a_whole(self) -> None:
        cents = melody(0, 0)
        cents[2 * RATE : 3 * RATE] += 45
        wave = voice(cents)
        made, scale = tuned(wave)
        self.assertLess(on_notes(wave, scale), 0.85)
        self.assertGreater(on_notes(made[SOFT], scale), 0.93)

    def test_the_movement_is_the_vibrato_that_was_sung(self) -> None:
        told = {
            way: movement(wave)
            for way, wave in ({"as it is": self.wave} | self.made).items()
        }
        self.assertAlmostEqual(told["as it is"]["moves"], 40 / 2**0.5, delta=3)
        self.assertAlmostEqual(told["as it is"]["vibrato"], 40 / 2**0.5, delta=4)
        self.assertAlmostEqual(told["as it is"]["rate"], 5.5, delta=0.5)
        self.assertLess(told[HARD]["moves"], 4)
        self.assertGreater(told[TURNED_ROUND]["moves"], 1.6 * told["as it is"]["moves"])
        self.assertLess(max(told["as it is"][part] for part in ("slow", "tremble")), 10)

    def test_a_second_code_brings_the_line_onto_the_same_notes(self) -> None:
        made, scale = tuned(self.wave, moved=read_along)
        self.assertGreater(on_notes(made[HARD], scale), 0.95)
        self.assertLess(on_notes(made[SOFT], scale), 0.6)
        self.assertLess(movement(made[HARD])["moves"], 5)
        self.assertGreater(
            np.sqrt(
                np.square(made[HARD] - self.made[HARD]).mean()
                / np.square(self.wave).mean()
            ),
            0.1,
        )
        steps = (
            np.abs(np.diff(made[HARD][0])).max() / np.abs(np.diff(self.wave[0])).max()
        )
        self.assertLess(steps, 1.5)

    def test_without_a_move_the_second_code_changes_nothing(self) -> None:
        fine = resampled(self.wave, self.wave.shape[1] * FINER)
        cut = cut_up(fine.mean(0), line_of(self.wave.mean(0)))
        self.assertTrue(
            np.array_equal(
                read_along(fine, cut, [np.zeros(len(run.marks)) for run in cut]), fine
            )
        )
        almost = read_along(fine, cut, [np.full(len(run.marks), 1e-09) for run in cut])
        self.assertLess(np.abs(almost - fine).max(), 1e-06)

    def test_a_still_line_can_be_given_the_vibrato_of_a_voice(self) -> None:
        still = voice(200 * (np.arange(4 * RATE) // RATE % 3.0))
        moved = tuned(still, (LIKE_A_VOICE,))[0][LIKE_A_VOICE]
        self.assertLess(movement(still)["moves"], 3)
        told = movement(moved)
        self.assertAlmostEqual(told["vibrato"], 31 / 2**0.5, delta=4)
        self.assertAlmostEqual(told["rate"], 5.1, delta=0.5)

    def test_every_held_note_is_told_with_its_own_stray(self) -> None:
        at = np.arange(4 * RATE) / RATE
        told = notes_held(
            voice(
                200 * np.floor(at / 2)
                + np.where(at < 2, 0, 40 * np.sin(2 * np.pi * 5.5 * at))
            )
        )
        still, moved = (
            [note for note in told if low <= note["at"] < low + 1.8]
            for low in (0, 2.05)
        )
        self.assertGreater(
            min(sum(note["seconds"] for note in notes) for notes in (still, moved)),
            1.2,
        )
        self.assertLess(max(note["strays"] for note in still), 3)
        self.assertGreater(min(note["strays"] for note in moved), 20)
        self.assertAlmostEqual(
            1200 * np.log2(moved[0]["hertz"] / still[0]["hertz"]), 200, delta=15
        )

    def test_many_notes_are_no_movement_and_a_step_is_shorter_than_a_glide(
        self,
    ) -> None:
        notes = 200 * (np.arange(4 * RATE) // int(0.4 * RATE) % 2.0)
        steps = movement(voice(notes))
        ramp = np.ones(int(0.15 * RATE)) / int(0.15 * RATE)
        glides = movement(voice(np.convolve(notes, ramp, "same")))
        self.assertLess(steps["moves"], 3)
        self.assertGreater(steps["with_changes"], 3 * steps["moves"])
        self.assertLess(steps["change"], 0.05)
        self.assertGreater(glides["change"], 0.09)

    def test_the_loudness_and_the_length_stay(self) -> None:
        for wave in self.made.values():
            self.assertEqual(wave.shape, self.wave.shape)
            self.assertAlmostEqual(
                np.square(wave).mean() / np.square(self.wave).mean(), 1, places=3
            )

    def test_a_line_is_told_from_noise(self) -> None:
        self.assertGreater(sings_a_line(self.wave), 0.9)
        self.assertLess(
            sings_a_line(0.1 * np.random.default_rng(0).standard_normal((2, 2 * RATE))),
            0.2,
        )


if __name__ == "__main__":
    unittest.main()
