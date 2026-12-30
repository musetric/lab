# ruff: noqa: PLR2004
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from musetric_toolkit.denoise_audio import rooms

RATE, STEP_S = (44100, 0.01)


def noise(seconds: float, level: float, seed: int, lows: float = 1.0) -> np.ndarray:
    count = round(seconds * RATE)
    spectrum = np.fft.rfft(np.random.default_rng(seed).normal(size=count))
    hertz = np.fft.rfftfreq(count, 1 / RATE)
    spectrum *= np.sqrt(300 / np.maximum(hertz, 30)) * np.where(hertz < 110, lows, 1)
    return level * np.fft.irfft(spectrum, count)


def when_sung(seconds: float, long_rests: bool = True) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    return (at % 1.2 < 0.9) & (~long_rests | (at % 12 < 8.4))


def singing(sung: np.ndarray, hertz: float = 220.0) -> np.ndarray:
    at = np.arange(len(sung)) / RATE
    soft = np.convolve(
        sung.astype(float), np.hanning(441) / np.hanning(441).sum(), "same"
    )
    return soft * sum(
        0.08 / n * np.sin(2 * np.pi * hertz * n * at + n) for n in range(1, 30)
    )


def floors_of(wave: np.ndarray, seconds: int) -> np.ndarray:
    return np.repeat(
        rooms.powers(wave[:, None].astype(np.float32), 4096, 1024).mean(0)[None],
        seconds,
        0,
    )


def heard(
    wave: np.ndarray, floors: np.ndarray, known: np.ndarray | None = None
) -> rooms.Heard:
    return rooms.rooms_heard(
        wave, RATE, floors, np.ones(len(floors), bool) if known is None else known
    )


def over_db(
    floors: np.ndarray,
    other: np.ndarray,
    first_hz: float = 150.0,
    last_hz: float = 9000.0,
) -> float:
    hertz = np.arange(floors.shape[-1]) * RATE / 4096
    here = (hertz >= first_hz) & (hertz < last_hz)
    return float(
        np.median(10 * np.log10(floors[..., here].mean(-1) / other[..., here].mean(-1)))
    )


class ARoomThatIsHeard(unittest.TestCase):

    def test_one_room_from_start_to_end_keeps_its_floor(self) -> None:
        room, sung = (noise(48, 0.0002, 1), when_sung(48))
        floors = floors_of(room, 48)
        found = heard(singing(sung) + room, floors)
        self.assertIsNone(found.turned)
        self.assertTrue(found.known.all())
        self.assertLess(abs(over_db(found.floors, floors)), 0.5)

    def test_a_take_after_silence_is_read_by_itself(self) -> None:
        rooms_of_takes = (noise(24, 0.0001, 1), noise(24, 0.001, 2))
        takes = [singing(when_sung(24)) + room for room in rooms_of_takes]
        first, second = (floors_of(room, 24) for room in rooms_of_takes)
        found = heard(
            np.concatenate([takes[0], np.zeros(RATE), takes[1]]),
            np.repeat(first[:1], 49, 0),
        )
        self.assertLess(abs(over_db(found.floors[2:22], first[:20])), 1.5)
        self.assertLess(abs(over_db(found.floors[27:47], second[:20])), 1.5)

    def test_a_take_without_a_rest_between_two_rooms_is_not_known(self) -> None:
        quiet, loud = (noise(24, 0.0001, 1), noise(24, 0.001, 2))
        between = singing(np.ones(12 * RATE, bool)) + noise(12, 0.0003, 3)
        gap = np.zeros(RATE)
        found = heard(
            np.concatenate(
                [
                    singing(when_sung(24)) + quiet,
                    gap,
                    between,
                    gap,
                    singing(when_sung(24)) + loud,
                ]
            ),
            np.repeat(floors_of(quiet, 24)[:1], 62, 0),
        )
        self.assertFalse(found.known[27:35].any())
        self.assertTrue(found.known[2:22].all() and found.known[40:60].all())

    def test_the_silence_of_an_editor_gives_no_floor(self) -> None:
        sung = when_sung(48)
        dither = np.random.default_rng(1).normal(size=len(sung)) * 2.0 ** (-20)
        found = heard(singing(sung) + dither, floors_of(dither, 48))
        self.assertFalse(found.known.any())

    def test_a_note_that_dies_away_raises_nothing(self) -> None:
        sung, room = (when_sung(48), noise(48, 0.0001, 1))
        after = np.arange(RATE) / RATE
        tail = np.random.default_rng(5).normal(size=RATE) * 10 ** (-1.5 * after) * 0.002
        wet = singing(sung) + room
        for at in np.flatnonzero(np.diff(sung.astype(int)) < 0):
            wet[at : at + RATE] += tail[: len(wet[at : at + RATE])]
        floors = floors_of(room, 48)
        found = heard(wet, floors)
        self.assertIsNone(found.turned)
        self.assertLess(over_db(found.floors, floors), 1.0)

    def test_a_gap_that_an_editor_copied_is_one_place(self) -> None:
        at = np.arange(12 * RATE) / RATE
        sung, unknown = ((at < 6) | (at > 6.5), np.zeros(48, bool))
        apart = singing(np.tile(sung, 4)) + noise(48, 0.001, 1)
        copied = np.tile(singing(sung) + noise(12, 0.001, 1), 4)
        floors = floors_of(noise(48, 0.001, 1), 48)
        self.assertTrue(heard(apart, floors, unknown).known.all())
        self.assertFalse(heard(copied, floors, unknown).known.any())

    def test_a_silence_in_the_last_second_breaks_nothing(self) -> None:
        sung, room = (when_sung(48), noise(48, 0.0001, 1))
        takes = singing(sung) + room
        takes[round(47.2 * RATE) : round(47.95 * RATE)] = 0
        found = heard(
            takes[: round(48.0 * RATE)], floors_of(room, 49), np.zeros(49, bool)
        )
        self.assertTrue(found.known[10:40].all())

    def test_a_sound_that_stands_in_one_rest_is_no_room_where_it_goes_lower_beside_it(
        self,
    ) -> None:
        sung, room = (when_sung(48), noise(48, 0.0001, 1))
        at = np.arange(len(sung)) / RATE
        breath = noise(48, 0.0008, 7) * ((at > 8.6) & (at < 11.8))
        floors = floors_of(room, 48)
        found = heard(singing(sung) + room + breath, floors)
        self.assertLess(over_db(found.floors[14:46], floors[14:46]), 1.0)
        nothing = heard(
            singing(sung) + room * 0.001 + breath, floors, np.zeros(48, bool)
        )
        self.assertFalse(nothing.known[14:46].any())

    def test_a_room_a_bit_louder_holds_beside_its_rests_and_glides_down_to_a_softer_one(
        self,
    ) -> None:
        at = np.arange(48 * RATE) / RATE
        soft = noise(48, 0.0001, 1)
        floors = floors_of(soft, 48)
        found = heard(
            singing(when_sung(48))
            + soft * np.where((at > 20.0) & (at < 22.0), 1, 10 ** (5.5 / 20)),
            floors,
        )
        over = np.array([over_db(row, floors[0], 300.0) for row in found.floors])
        self.assertLess(np.abs(np.r_[over[4:16], over[28:44]] - 5.5).max(), 1.0)
        self.assertLess(np.abs(over[20:22]).max(), 1.0)
        self.assertLess(np.abs(np.diff(over)).max(), 2.5)

    def test_the_nearest_rests_set_the_level_and_a_short_dip_does_not(self) -> None:
        room, sung = (noise(48, 0.0002, 1), when_sung(48))
        floors, dips = (floors_of(room, 48), np.ones(len(room)))
        for second in np.arange(9.0, 47.0, 12.0):
            dips[round(second * RATE) :][: round(0.02 * RATE)] = 10 ** (-3 / 20)
        found = heard(singing(sung) + room * dips, floors * 10 ** (-0.3))
        self.assertLess(abs(over_db(found.floors[6:42], floors[6:42])), 0.8)

    def test_an_octave_with_a_hum_rises_with_its_neighbours(self) -> None:
        room, sung, at = (
            noise(48, 0.0002, 1),
            when_sung(48),
            np.arange(48 * RATE) / RATE,
        )
        floors = floors_of(room, 48)
        found = heard(
            singing(sung) + room + 0.0003 * np.sin(2 * np.pi * 3107 * at),
            floors * 10 ** (-0.6),
        )
        self.assertLess(abs(over_db(found.floors[6:42], floors[6:42], 2100, 2900)), 1.5)


class RestsThatAreNoRests(unittest.TestCase):

    def test_soft_beginnings_of_sounds_do_not_lift_the_floor(self) -> None:
        sung, at = (when_sung(48), np.arange(48 * RATE) / RATE)
        room = np.diff(noise(48, 0.001, 1), append=0.0)
        softly = noise(48, 0.00024, 6) * ((at % 12 > 8.7) & (at % 12 < 9.6))
        floors = floors_of(room, 48)
        found = heard(singing(sung) + room + softly, floors)
        self.assertLess(
            max(over_db(row, floors[0], 150, 700) for row in found.floors), 0.7
        )
        self.assertGreater(len(found.told["no_rests_s"]), 2)

    def test_a_cell_that_rises_towards_a_sound_is_no_rest(self) -> None:
        room, at = (noise(12, 0.0001, 1), np.arange(12 * RATE) / RATE)
        rising = noise(12, 0.0001, 5) * np.where((at > 5.6) & (at < 6.0), 2.5, 0)
        windows = rooms.even_windows(
            (room + rising + singing((at > 6.0) & (at < 8.0)))[:, None].astype(
                np.float32
            ),
            RATE,
        )
        kept = np.flatnonzero(windows.still)
        no_rest = windows.at[kept[rooms.over_the_rests_beside(windows, kept)]]
        self.assertTrue(
            len(no_rest) and (no_rest > 5.4).all() and (no_rest < 6.0).all()
        )

    def test_a_rest_that_stands_long_is_a_rest_even_if_others_are_softer(self) -> None:
        room, at = (noise(24, 0.0001, 1), np.arange(24 * RATE) / RATE)
        sung = (at % 6 > 3.0) & (at % 6 < 5.0)
        windows = rooms.even_windows(
            (room * np.where((at > 11.5) & (at < 15.0), 2.5, 1) + singing(sung))[
                :, None
            ].astype(np.float32),
            RATE,
        )
        kept = np.flatnonzero(windows.still)
        inside = (windows.at[kept] > 12.0) & (windows.at[kept] < 14.6)
        self.assertGreater(inside.sum(), 100)
        self.assertFalse(rooms.over_the_rests_beside(windows, kept)[inside].any())

    def test_a_higher_floor_needs_two_rests_that_agree(self) -> None:
        room, at = (noise(48, 0.0001, 1), np.arange(48 * RATE) / RATE)
        lower = floors_of(room, 48)
        for rests, holds in (((20.0,), False), ((14.0, 26.0), True)):
            louder = np.any([(at > first) & (at < first + 1.0) for first in rests], 0)
            wave = (room * np.where(louder, 3.0, 1.0) + singing(~louder))[
                :, None
            ].astype(np.float32)
            windows = rooms.even_windows(wave, RATE)
            bare = np.flatnonzero(windows.still)
            by_bare, by_all = (
                rooms.Heard(floors, np.ones(48, bool), None, {})
                for floors in (np.r_[lower[:10], 9 * lower[10:30], lower[30:]], lower)
            )
            found = rooms.lower_unless_agreed(wave, windows, bare, by_bare, by_all)
            self.assertEqual(found.told["not_agreed_s"], [] if holds else [[10, 30]])
            self.assertLess(
                abs(
                    over_db(found.floors[10:30], lower[10:30]) - (9.5 if holds else 0.0)
                ),
                0.2,
            )

    def test_one_octave_alone_needs_two_rests_that_agree_as_well(self) -> None:
        room, at, hertz = (
            noise(48, 0.0001, 1),
            np.arange(48 * RATE) / RATE,
            np.fft.rfftfreq(48 * RATE, 1 / RATE),
        )
        lower, bins = (floors_of(room, 48), np.arange(2049) * RATE / 4096)
        octave, only = (
            (bins >= 1000) & (bins < 2000),
            np.fft.irfft(
                np.fft.rfft(room) * ((hertz >= 1000) & (hertz < 2000)), 48 * RATE
            ),
        )
        higher = lower.copy()
        higher[10:30, octave] *= 9
        for rests, softer, holds in (
            ((20.0,), (), False),
            ((14.0, 26.0), (), True),
            ((14.0, 26.0), (12.0, 17.0, 20.0, 23.0, 28.5), False),
        ):
            louder, soft = (
                (
                    np.any([(at > first) & (at < first + 1.0) for first in some], 0)
                    if some
                    else np.zeros(len(at), bool)
                )
                for some in (rests, softer)
            )
            wave = (room + 2 * only * louder + singing(~louder & ~soft))[
                :, None
            ].astype(np.float32)
            windows = rooms.even_windows(wave, RATE)
            by_bare, by_all = (
                rooms.Heard(floors, np.ones(48, bool), None, {})
                for floors in (higher, lower)
            )
            found = rooms.lower_unless_agreed(
                wave, windows, np.flatnonzero(windows.still), by_bare, by_all
            )
            self.assertEqual(
                [
                    some
                    for some in found.told["changed_s"]
                    if some[0] < 30 and some[1] > 10
                ],
                [[0, 48, 1000.0, 2000.0]] if holds else [],
            )
            self.assertTrue(np.array_equal(found.floors, higher if holds else lower))

    def chosen(
        self, level: float, by_bare: np.ndarray, by_all: np.ndarray, sounds: float = 0.0
    ) -> rooms.Heard:
        wave = (noise(48, level, 1) + singing(when_sung(48)))[:, None].astype(
            np.float32
        )
        windows, known = (rooms.even_windows(wave, RATE), np.ones(48, bool))
        higher = (
            windows.level + sounds * ((windows.at > 14) & (windows.at < 36))[:, None]
        )
        return rooms.lower_unless_agreed(
            wave,
            replace(windows, level=higher),
            np.flatnonzero(windows.still),
            rooms.Heard(by_bare, known, None, {}),
            rooms.Heard(by_all, known, None, {}),
        )

    def test_the_floor_that_lies_nearer_to_the_bare_rests_stands(self) -> None:
        loud = floors_of(noise(48, 0.0003, 1), 48)
        fallen = np.r_[loud[:20], loud[20:30] * 0.1, loud[30:]]
        found = self.chosen(0.0003, fallen, loud)
        self.assertEqual(found.told["changed_s"], [])
        self.assertLess(abs(over_db(found.floors[20:30], loud[20:30])), 0.2)
        found = self.chosen(0.0003 * 10 ** (-0.5), fallen, loud)
        self.assertEqual(
            {tuple(some[:2]) for some in found.told["changed_s"]}, {(0, 48)}
        )
        self.assertTrue(np.array_equal(found.floors, fallen))

    def test_each_octave_chooses_for_itself(self) -> None:
        loud = floors_of(noise(48, 0.0003, 1), 48)
        fallen, hertz = (loud * 0.1, np.arange(loud.shape[1]) * RATE / 4096)
        half = noise(48, 0.0003, 1)
        spectrum, at = (np.fft.rfft(half), np.fft.rfftfreq(len(half), 1 / RATE))
        wave = (
            np.fft.irfft(spectrum * np.where(at < 500, 1, 10 ** (-0.5)), len(half))
            + singing(when_sung(48))
        )[:, None].astype(np.float32)
        windows, known = (rooms.even_windows(wave, RATE), np.ones(48, bool))
        found = rooms.lower_unless_agreed(
            wave,
            windows,
            np.flatnonzero(windows.still),
            rooms.Heard(fallen, known, None, {}),
            rooms.Heard(loud, known, None, {}),
        )
        low, high = ((hertz > 130) & (hertz < 450), (hertz > 550) & (hertz < 15000))
        self.assertTrue(np.array_equal(found.floors[:, low], loud[:, low]))
        self.assertTrue(np.array_equal(found.floors[:, high], fallen[:, high]))

    def test_sounds_far_over_both_floors_do_not_choose_the_higher_one(self) -> None:
        floors = floors_of(noise(48, 0.0001, 1), 48)
        found = self.chosen(
            0.0001, floors, np.r_[floors[:20], floors[20:30] * 4, floors[30:]], 25.0
        )
        self.assertTrue(np.array_equal(found.floors, floors))

    def test_with_too_few_bare_rests_the_floor_of_all_rests_stays_and_is_doubtful(
        self,
    ) -> None:
        room = noise(48, 0.0001, 1)
        wave = (room + singing(when_sung(48)))[:, None].astype(np.float32)
        windows = rooms.even_windows(wave, RATE)
        lower, known = (floors_of(room, 48), np.arange(48) < 20)
        found = rooms.lower_unless_agreed(
            wave,
            windows,
            np.flatnonzero(windows.still),
            rooms.Heard(lower * 0.1, known, None, {}),
            rooms.Heard(lower, np.ones(48, bool), None, {}),
        )
        self.assertTrue(found.known.all())
        self.assertEqual(found.told["floor_doubtful_s"], [[20, 48]])
        self.assertLess(abs(over_db(found.floors[20:], lower[20:])), 0.1)

    def test_a_floor_is_read_with_the_same_leak_of_a_hum_as_the_windows(self) -> None:
        loud = noise(24, 0.0001, 1) + 0.05 * np.sin(
            2 * np.pi * 101 * np.arange(24 * RATE) / RATE
        )
        windows = rooms.powers(
            loud[:, None].astype(np.float32), rooms.SIZE, rooms.HOP
        ).mean(0)[None]
        read = rooms.seen_in_octaves(floors_of(loud, 1), RATE)
        self.assertLess(
            np.abs(rooms.db(read) - rooms.db(rooms.in_octaves(windows, RATE))).max(),
            1.0,
        )


class ANoiseThatFallsWithTheVoice(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.sung = when_sung(48)
        cls.room = noise(48, 0.0004, 1, lows=3.0)
        held = (
            np.convolve(cls.sung.astype(float), np.ones(round(0.6 * RATE)), "same") > 0
        )
        cls.open = np.convolve(
            held.astype(float), np.hanning(441) / np.hanning(441).sum(), "same"
        )
        cls.floors = floors_of(noise(48, 4e-05, 1), 48)
        cls.found = heard(
            (singing(cls.sung) + cls.room) * (0.1 + 0.9 * cls.open), cls.floors
        )

    def test_the_gaps_tell_how_far_it_is_turned_down(self) -> None:
        self.assertAlmostEqual(self.found.told["turned_down_by_db"], 20, delta=1.5)
        self.assertLess(abs(over_db(self.found.floors, self.floors)), 0.1)
        self.assertLess(
            abs(over_db(self.found.turned.floors[-1], floors_of(self.room, 48))), 2.0
        )

    def test_it_is_closed_in_the_rests_and_open_under_the_voice(self) -> None:
        inside = np.convolve(self.open, np.ones(8820) / 8820, "same")
        self.assertLess(self.found.turned.opening[inside < 0.001].mean(), 0.1)
        self.assertGreater(
            self.found.turned.opening[self.sung].mean(), 0.95 * (rooms.OPENS_IN - 1)
        )

    def test_a_breath_in_a_long_rest_is_not_the_open_room(self) -> None:
        breath, seconds = (np.zeros(len(self.sung)), (10.2, 10.7))
        first, last = (round(second * RATE) for second in seconds)
        breath[first:last] = np.diff(
            noise(seconds[1] - seconds[0], 0.001, 5), append=0.0
        ) * np.hanning(last - first)
        found = heard(
            (singing(self.sung) + self.room) * (0.1 + 0.9 * self.open) + breath,
            self.floors,
        )
        self.assertAlmostEqual(found.told["turned_down_by_db"], 20, delta=1.5)
        self.assertLess(
            found.turned.opening[first:last].max(), 0.6 * (rooms.OPENS_IN - 1)
        )

    def test_the_floor_follows_a_room_that_shuts_slowly(self) -> None:
        at = np.arange(len(self.sung)) / RATE
        last_open = np.maximum.accumulate(np.where(self.open > 0.5, at, 0.0))
        gain = np.maximum(
            0.1 + 0.9 * self.open, 10 ** (-np.minimum(at - last_open, 1.0))
        )
        found, shuts = (
            heard((singing(self.sung) + self.room) * gain, self.floors),
            slice(round(8.5 * RATE), round(9.2 * RATE)),
        )
        away = found.turned.opening / (rooms.OPENS_IN - 1) - 1 - np.log10(gain)
        self.assertLess(np.abs(away[shuts]).max(), 0.15)

    def test_a_breath_over_a_room_half_open_takes_no_more_than_the_room(self) -> None:
        breath, (first, last) = (
            np.zeros(len(self.sung)),
            (round(second * RATE) for second in (10.2, 10.9)),
        )
        breath[first:last] = noise(0.7, 0.004, 5) * np.hanning(last - first)
        spectrum, hertz = (np.fft.rfft(breath), np.fft.rfftfreq(len(breath), 1 / RATE))
        found = heard(
            (singing(self.sung) + self.room) * (0.1 + 0.9 * self.open)
            + np.fft.irfft(spectrum * (hertz < 7000), len(breath)),
            self.floors,
        )
        self.assertLess(found.turned.opening[first:last].max(), 0.5)

    def test_a_soft_breath_in_a_shut_room_does_not_open_it(self) -> None:
        breath, (first, last) = (
            np.zeros(len(self.sung)),
            (round(second * RATE) for second in (10.2, 10.9)),
        )
        breath[first:last] = noise(0.7, 5e-05, 5) * np.hanning(last - first)
        found = heard(
            (singing(self.sung) + self.room) * (0.1 + 0.9 * self.open) + breath,
            self.floors,
        )
        self.assertEqual(found.turned.opening[first:last].max(), 0)

    def test_the_lows_are_read_under_held_notes(self) -> None:
        self.assertLess(
            abs(
                over_db(
                    self.found.turned.floors[-1, 4:44],
                    floors_of(self.room, 40),
                    35,
                    100,
                )
            ),
            2.0,
        )


class LowsUnderSinging(unittest.TestCase):

    def test_what_moves_with_the_voice_is_no_floor(self) -> None:
        sung = when_sung(48, long_rests=False)
        swells = (
            noise(48, 0.01, 3, lows=3.0)
            * np.abs(np.sin(np.pi * np.arange(48 * RATE) / RATE / 1.2)) ** 6
        )
        steady, moving = (
            rooms.lows_under_singing(
                (singing(sung) + one)[:, None].astype(np.float32), RATE, None, 48
            )
            for one in (noise(48, 0.001, 4, lows=3.0), swells)
        )
        low = slice(4, 9)
        self.assertGreater(np.isfinite(steady[10:38, low]).mean(), 0.9)
        self.assertLess(np.isfinite(moving[10:38, low]).mean(), 0.1)

    def test_the_lowest_partial_is_never_read(self) -> None:
        lows = rooms.lows_under_singing(
            (singing(when_sung(48, long_rests=False), 110.0) + noise(48, 0.001, 4))[
                :, None
            ].astype(np.float32),
            RATE,
            None,
            48,
        )
        self.assertFalse(np.isfinite(lows[:, round(90 / RATE * 4096) :]).any())


if __name__ == "__main__":
    unittest.main()
