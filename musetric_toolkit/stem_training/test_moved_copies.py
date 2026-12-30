# ruff: noqa: PLR2004
from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from musetric_toolkit.stem_training import moved_copies
from musetric_toolkit.stem_training.examples import as_stored, read_pinned
from musetric_toolkit.stem_training.moved_copies import (
    MOVING,
    STILL,
    Take,
    copies,
    fitted_to,
    pieces_of,
    wanted_of,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.tuning import movement


def played(seconds: float, note_s: float = 1.5) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    phase = (
        2
        * np.pi
        * np.cumsum(330 * 2 ** (200 * np.floor(at / note_s % 3) / 1200))
        / RATE
    )
    tone = sum(np.sin(k * phase) / k for k in range(1, 12)) * 0.1
    return (tone * (at % 6 < 5.6))[None].astype(np.float32)


def moves(wave: np.ndarray) -> dict[str, float]:
    return movement(np.repeat(wave, 2, 0).astype(np.float64))


class MovedCopiesTest(unittest.TestCase):

    def test_a_still_copy_stays_still_and_a_moving_one_moves_like_a_singer(
        self,
    ) -> None:
        wave = played(24)
        (still, *moving), told = copies(wave, [(STILL, 0), (MOVING, 1), (MOVING, 2)])
        self.assertGreater(told["line"], 0.9)
        self.assertLess(moves(still)["moves"], 3)
        for one in moving:
            self.assertEqual(one.shape, wave.shape)
            self.assertAlmostEqual(
                float(np.square(one).mean() / np.square(wave).mean()), 1, places=3
            )
            self.assertGreater(moves(one)["moves"], 6)
            self.assertGreater(moves(one)["change"], 0.012)
        self.assertGreater(np.abs(moving[0] - moving[1]).max(), 0.01)

    def test_a_wandering_copy_strays_as_far_as_its_lender_and_glides_no_more_than_the_still_one(  # noqa: E501
        self,
    ) -> None:
        at = np.arange(80) * 0.01
        lenders = [
            ("one", [10 * np.sin(2 * np.pi * (5 + part) * at) for part in range(6)])
        ]
        take = Take(played(24))
        still, ((wandering, told),) = (
            take.copy(STILL, 0),
            take.lent([1, 2, 3], lenders, 1),
        )
        self.assertTrue(6.5 <= told["moves"] <= 10, told)
        self.assertEqual(told["lent_by"], ["one"])
        self.assertGreater(take.told["held_whole_s"], 15)
        self.assertAlmostEqual(moves(wandering)["moves"], told["moves"], delta=0.5)
        self.assertLess(moves(still)["moves"], 3)
        self.assertLess(moves(wandering)["change"], moves(still)["change"] + 0.01)

    def test_the_wandering_of_a_band_is_spread_evenly_and_a_copy_comes_near_what_is_wanted(  # noqa: E501
        self,
    ) -> None:
        wanted = [wanted_of(number) for number in range(70)]
        self.assertTrue(
            all(
                8 <= sum(low <= one < low + 1 for one in wanted) <= 12
                for low in range(3, 10)
            ),
            wanted,
        )
        at = np.arange(0, 3, 0.01)
        lenders = [
            ("one", [6 * np.sin(2 * np.pi * (5 + part) * at) for part in range(6)]),
            ("far", [20 * np.sin(2 * np.pi * 5 * at)] * 6),
        ]
        ((who, lines),) = fitted_to(4, lenders)
        self.assertEqual(who, "one")
        self.assertAlmostEqual(
            float(np.median([np.median(np.abs(line)) for line in lines])), 4, delta=0.01
        )
        take, wide = (
            Take(played(24)),
            [
                (
                    "one",
                    [
                        size * np.sin(2 * np.pi * 5 * at)
                        for size in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
                    ],
                )
            ],
        )
        for wanted in (4.0, 6.0):
            _, told = take.lent_near([1, 2, 3], wide, wanted)
            self.assertLessEqual(abs(told["moves"] - wanted), 1.5)

    def test_pauses_stay_as_they_were(self) -> None:
        wave = played(24)
        moved = copies(wave, [(MOVING, 1)])[0][0]
        for begin in (5.7, 11.7, 17.7):
            pause = slice(int(begin * RATE), int((begin + 0.2) * RATE))
            self.assertLess(np.abs(moved[:, pause]).max(), 0.002)

    def test_a_long_file_is_cut_where_it_is_quiet_and_without_a_step(self) -> None:
        wave = played(100)
        cuts = [begin for begin, _ in pieces_of(wave)][1:]
        self.assertGreater(len(cuts), 1)
        for cut in cuts:
            self.assertGreater(cut / RATE % 6, 5.55)
        steady = played(70, 1000)
        still = copies(steady, [(STILL, 0)])[0][0]
        self.assertLess(
            np.abs(np.diff(still)).max(), 1.5 * np.abs(np.diff(steady)).max()
        )

    def test_noise_has_no_line_and_gets_no_copy(self) -> None:
        noise = (
            np.random.default_rng(1).standard_normal((1, 5 * RATE)).astype(np.float32)
            * 0.1
        )
        self.assertEqual(copies(noise, [(STILL, 0)])[0], [])

    def test_a_band_that_is_a_mix_less_its_voice_has_no_files_of_its_own(self) -> None:
        recipe = {"data_folder": "round-8"}
        band = {
            "name": "instrumental",
            "sources": [
                {"path": "mix.flac"},
                {"path": "voice.flac", "gain": -1.0},
                {"path": "guitar.wav", "gain": -1.4},
            ],
        }
        clip = {
            "tracks": [{"name": "voice", "sources": [{"path": "voice.flac"}]}, band]
        }
        self.assertEqual(moved_copies.files_of_band(recipe, clip, band), [])
        clip["tracks"][0]["sources"] = [{"path": "another.flac"}]
        self.assertEqual(moved_copies.files_of_band(recipe, clip, band), [])
        for source in band["sources"]:
            source["gain"] = [0.5, 0.4]
        self.assertEqual(
            moved_copies.files_of_band(recipe, clip, band),
            ["round-8/mix.flac", "round-8/voice.flac", "round-8/guitar.wav"],
        )

    def test_a_loud_band_is_read_back_as_it_was_made(self) -> None:
        loud = (
            np.random.default_rng(1)
            .uniform(-0.9999, 0.9999, (2, RATE))
            .astype(np.float32)
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(moved_copies, "DATA", pathlib.Path(folder)),
        ):
            file = moved_copies.kept(pathlib.Path(folder), "loud", loud)
            stored = as_stored(read_pinned(moved_copies.DATA, file)[0]).numpy()
        self.assertLessEqual(np.abs(stored - 32767 * loud).max(), 0.51)

    def test_a_chord_is_not_one_note(self) -> None:
        at = np.arange(6 * RATE) / RATE

        def note(hertz):
            return (
                sum(
                    np.sin(2 * np.pi * hertz * over * at + over) / over
                    for over in range(1, 8)
                )
                / 10
            )

        def told(steps):
            return moved_copies.one_note(
                sum(note(440 * 2 ** (step / 12)) for step in steps),
                moved_copies.line_of(
                    sum(note(440 * 2 ** (step / 12)) for step in steps)
                ),
            )

        self.assertGreater(told((0,)), 0.95)
        for chord in ((0, 4), (0, 7), (0, 4, 7), (0, 3, 7), (0, 4, 7, 12)):
            self.assertLess(told(chord), moved_copies.LEAST_ONE_NOTE)

    def test_the_moving_part_is_told_over_the_whole_file(self) -> None:
        wave = played(40)
        still, moving = copies(wave, [(STILL, 0), (MOVING, 3)])[0]
        self.assertLess(moved_copies.held_told(still[0])["moving_share"], 0.05)
        self.assertGreater(
            moved_copies.held_told(moving[0])["moving_share"], moved_copies.LEAST_MOVING
        )

    def test_a_second_is_heard_within_15_db_of_the_mix(self) -> None:
        own, mix = (
            np.zeros((2, 4 * RATE), np.float32),
            np.full((2, 4 * RATE), 0.1, np.float32),
        )
        own[:, RATE : 2 * RATE], own[:, 2 * RATE : 3 * RATE] = (0.02, 0.01)
        self.assertEqual(moved_copies.heard_in(own, mix), "0100")

    def test_what_holds_or_doubles_the_voice_is_no_instrument(self) -> None:
        voice, other = (played(40), played(40, 0.7)[:, ::-1].copy())

        def beside(own):
            return moved_copies.is_no_voice(
                moved_copies.beside_voices(
                    own,
                    moved_copies.line_of(own.mean(0)),
                    {"dry_lead": (voice, moved_copies.line_of(voice.mean(0)))},
                )
            )

        self.assertFalse(beside(voice))
        self.assertFalse(beside(other + 0.2 * np.roll(voice, 300)))
        noise = (
            np.random.default_rng(1).standard_normal(voice.shape).astype(np.float32)
            * 0.1
        )
        self.assertTrue(beside(noise))

    def test_takes_of_one_part_count_once(self) -> None:
        names = ("guitar_solo_l", "guitar_solo_r", "Tall Oak Tree5", "keys_synth_hi")
        self.assertEqual(
            [moved_copies.TAKE.sub("", name) for name in names],
            ["guitar_solo", "guitar_solo", "Tall Oak Tree", "keys_synth"],
        )


if __name__ == "__main__":
    unittest.main()
