# ruff: noqa: PLR2004
import unittest

import numpy as np
import torch

from musetric_toolkit.denoise_audio import (
    held_tones,
    noise_floor,
    rest_floor,
    tensors,
)

RATE, SECONDS = 44100, 24
ROOM_DB, RINGS_AT, HERTZ, SHAPE_DB = (
    -100.0,
    20,
    np.arange(noise_floor.BINS) * RATE / noise_floor.SIZE,
    np.array([-6.0, 0.0, -6.0]),
)
RESTS = (10, SECONDS)


def rows(seconds: int, tone_db: float | None = None) -> np.ndarray:
    level = np.full((seconds, noise_floor.BINS), ROOM_DB)
    if tone_db is not None:
        level[:, RINGS_AT - 1 : RINGS_AT + 2] = tone_db + SHAPE_DB
    return 10 ** (level / 10)


def power_of(rest_tone_db: np.ndarray, rest_room_db: float = ROOM_DB) -> torch.Tensor:
    second = np.minimum(
        (
            np.arange(round(SECONDS * RATE / noise_floor.HOP)) * noise_floor.HOP / RATE
        ).astype(int),
        SECONDS - 1,
    )
    level = np.full((len(second), noise_floor.BINS), ROOM_DB)
    level[second >= RESTS[0]] = rest_room_db
    level[second < RESTS[0], 10:400] = -30.0
    level[:, RINGS_AT - 1 : RINGS_AT + 2] = np.maximum(
        level[:, RINGS_AT - 1 : RINGS_AT + 2], rest_tone_db[second][:, None] + SHAPE_DB
    )
    return tensors.tensor((10 ** (level / 10)).astype(np.float32))


def tones(
    rest_tone_db: np.ndarray,
    floors: np.ndarray,
    hums_hz: tuple[float, ...] = (),
    turned_down_db: float = 0.0,
) -> np.ndarray:
    return (
        held_tones.held_tones(
            power_of(rest_tone_db, ROOM_DB - turned_down_db),
            floors.astype(np.float32),
            RATE,
            hums_hz,
            turned_down_db,
        ).max(1)
        > 0
    )


def song(seconds: int) -> np.ndarray:
    at = np.arange(seconds * RATE) / RATE
    voice = sum(0.1 / n * np.sin(2 * np.pi * 330 * n * at) for n in range(1, 9))
    voice *= np.clip(np.minimum(at % 5 - 2, 5 - at % 5) / 0.02, 0, 1)
    hiss = 1e-4 * np.random.default_rng(3).normal(size=len(at))
    return (voice + hiss)[:, None]


def held_note(seconds: int, first: float, last: float) -> np.ndarray:
    at = np.arange(seconds * RATE) / RATE
    note = sum(2e-3 / n**2 * np.sin(2 * np.pi * 221 * n * at) for n in range(1, 5))
    return (note * np.clip(np.minimum(at - first, last - at) / 0.05, 0, 1))[:, None]


class HeldTones(unittest.TestCase):
    def test_a_tone_that_every_far_rest_holds_at_its_level_is_the_room(self) -> None:
        self.assertFalse(tones(np.full(SECONDS, -70.0), rows(SECONDS, -70.0)).any())

    def test_a_note_that_dies_away_in_the_rests_is_not_the_room(self) -> None:
        falls = np.r_[
            np.full(RESTS[0] + 3, -70.0), np.full(SECONDS - RESTS[0] - 3, ROOM_DB)
        ]
        self.assertTrue(tones(falls, rows(SECONDS, -70.0)).all())

    def test_a_hum_is_still_shown_by_rests_that_an_editor_turned_down(self) -> None:
        self.assertTrue(tones(np.full(SECONDS, -85.0), rows(SECONDS, -70.0)).all())
        self.assertFalse(
            tones(
                np.full(SECONDS, -85.0), rows(SECONDS, -70.0), turned_down_db=15.0
            ).any()
        )

    def test_a_multiple_of_a_named_hum_is_the_room(self) -> None:
        hertz = float(HERTZ[RINGS_AT])
        self.assertFalse(
            tones(
                np.full(SECONDS, ROOM_DB), rows(SECONDS, -70.0), hums_hz=(hertz / 3,)
            ).any()
        )
        self.assertTrue(
            tones(
                np.full(SECONDS, ROOM_DB), rows(SECONDS, -70.0), hums_hz=(hertz / 3.5,)
            ).all()
        )

    def test_a_floor_without_a_tone_comes_back_as_it_was(self) -> None:
        read = rest_floor.Floor(
            tensors.tensor(rows(SECONDS).astype(np.float32)),
            np.ones(SECONDS, bool),
            [],
            0.0,
            [],
        )
        asked, told = held_tones.without_held_tones(
            read,
            tensors.tensor(
                np.random.default_rng(0)
                .normal(size=(SECONDS * RATE, 1))
                .astype(np.float32)
                * 1e-4
            ),
            RATE,
        )
        self.assertTrue(torch.equal(asked.floors, read.floors))
        self.assertTrue(asked.known.all())
        self.assertEqual(told["held_tones_s"], 0)

    def test_seconds_the_rooms_doubt_are_not_known(self) -> None:
        read = rest_floor.Floor(
            tensors.tensor(rows(SECONDS).astype(np.float32)),
            np.ones(SECONDS, bool),
            [],
            0.0,
            [],
            heard={"floor_doubtful_s": [[4, 9]]},
        )
        asked, told = held_tones.without_held_tones(
            read, tensors.tensor(np.zeros((SECONDS * RATE, 1), np.float32)), RATE
        )
        self.assertEqual(np.flatnonzero(~asked.known).tolist(), [4, 5, 6, 7, 8, 9])
        self.assertEqual(told["floor_doubted_s"], 6)

    def test_a_note_held_through_a_song_is_not_taken_and_its_room_is_found(
        self,
    ) -> None:
        lead = song(60)
        with_note = lead + held_note(60, 6, 58)
        near = np.abs(HERTZ - 221) < 12
        level = {}
        with torch.inference_mode():
            for name, wave in (("bare", lead), ("read", with_note)):
                audio = tensors.tensor(wave.astype(np.float32))
                read = rest_floor.floor_of(wave, audio, RATE, True)
                asked, _ = held_tones.without_held_tones(read, audio, RATE)
                level[name], level[name + " asked"] = (
                    10 * np.log10(tensors.array(one.floors)[12:55] + 1e-20)
                    for one in (read, asked)
                )
                self.assertTrue(np.asarray(asked.known).all())
        self.assertTrue(np.array_equal(level["bare"], level["bare asked"]))
        self.assertGreater(
            np.median(level["read"][:, near].max(1) - level["bare"][:, near].max(1)), 15
        )
        self.assertLess(
            np.abs(
                level["read asked"][:, near].max(1) - level["bare"][:, near].max(1)
            ).max(),
            4,
        )
        body = (HERTZ > 300) & (HERTZ < 6000)
        self.assertLess(
            np.abs((level["read asked"] - level["bare"])[:, body].mean(1)).max(), 3
        )


if __name__ == "__main__":
    unittest.main()
