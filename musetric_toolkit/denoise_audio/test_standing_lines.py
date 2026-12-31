# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import gates
from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio.editions.steady_cut_576061 import steady_cut
from musetric_toolkit.denoise_audio.standing_lines import (
    STEP_S,
    heard_there,
    lines_by_name,
    one_wave,
    standing_lines,
    straight_wave,
    turn_of,
)
from musetric_toolkit.denoise_audio.tensors import tensor

RATE, HOP = 44100, 512
AT = np.arange(24 * RATE) / RATE


def tone(hertz: float, size: float) -> np.ndarray:
    return size * np.sin(2 * np.pi * hertz * AT + 0.3)[:, None]


def hiss(size: float, seed: int) -> np.ndarray:
    return size * np.random.default_rng(seed).normal(size=(len(AT), 1))


def gliding() -> np.ndarray:
    pitch = 220 * 2 ** (np.sin(2 * np.pi * 0.7 * AT) / 6)
    turns = 2 * np.pi * np.cumsum(pitch) / RATE
    return (
        sum(0.1 / step * np.sin(step * turns) for step in range(1, 13))
        * (AT % 6 >= 2.5)
    )[:, None]


def rests() -> np.ndarray:
    return (AT[::HOP] % 6 < 2.4).astype(float)


def db(wave: np.ndarray) -> float:
    return 10 * np.log10(np.square(wave).mean() + 1e-20)


class StandingLines(unittest.TestCase):
    def test_lines_go_whole_under_a_moving_voice(self) -> None:
        lines = tone(1000.3, 0.004) + tone(3150.0, 0.003) + tone(120.1, 0.006)
        taken, named = standing_lines(
            gliding() + hiss(1e-4, 1) + lines, rests(), HOP, RATE
        )
        self.assertEqual(sorted(round(line.hertz) for line in named), [120, 1000, 3150])
        sung = (AT % 6 >= 2.8) & (AT % 6 < 5.7)
        self.assertLess(db((taken - lines)[sung]), db(lines[sung]) - 10)

    def test_a_steady_whine_is_one_wave_and_a_moving_one_is_not(self) -> None:
        turns, quiet = (
            np.exp(1j * np.linspace(0, 9, 400))[:, None],
            np.arange(400) % 100 < 45,
        )
        read = turns * np.where(quiet, 1.0, 0.4)[:, None]
        whole = one_wave(turns * np.where(quiet, 1.0, 6.0)[:, None], quiet, read)
        self.assertLess(np.ptp(20 * np.log10(np.abs(whole))), 1)
        self.assertIsNone(
            one_wave(
                turns * np.where(np.arange(400) < 200, 1.0, 3.0)[:, None], quiet, read
            )
        )
        self.assertIsNone(one_wave(turns, np.arange(400) % 100 < 5, read))
        wave, sure = straight_wave(
            turns * np.where(np.arange(400) < 200, 1, 1j)[:, None], quiet
        )
        self.assertLess(np.abs(wave[:140] - turns[:140]).max(), 0.1)
        self.assertEqual(
            (
                sure[:140].min(),
                straight_wave(
                    turns * np.where(np.arange(400) < 200, 1.0, 3.0)[:, None], quiet
                )[1].max(),
            ),
            (1, 0),
        )

    def test_a_faint_whine_keeps_its_phase_up_to_the_first_loud_note(self) -> None:
        whine = tone(1000.0, 1e-4)
        taken, named = standing_lines(
            gliding() + hiss(3e-6, 13) + whine, rests(), HOP, RATE
        )
        self.assertEqual([round(line.hertz) for line in named], [1000])
        self.assertLess(db(taken[RATE:-RATE] - whine[RATE:-RATE]), db(whine) - 20)

    def test_one_long_rest_and_a_short_one_far_away_tell_a_hum(self) -> None:
        long, short = (AT[::HOP] > 3.0) & (AT[::HOP] < 3.8), (AT[::HOP] > 12.0) & (
            AT[::HOP] < 12.3
        )
        audio = gliding() + hiss(1e-4, 12) + tone(120.1, 0.006)
        self.assertEqual(standing_lines(audio, long.astype(float), HOP, RATE)[1], [])
        self.assertIn(
            120,
            [
                round(line.hertz)
                for line in standing_lines(
                    audio, (long | short).astype(float), HOP, RATE
                )[1]
            ],
        )

    def test_a_laid_line_is_told_missing_only_where_the_recording_stays_far_under_it(
        self,
    ) -> None:
        line, at = np.ones((200, 1), complex), np.arange(200)
        slow = (
            np.where((at > 80) & (at < 120), 0.2, 1.0)[:, None]
            + np.where(at > 150, 0.9 * np.exp(1j * at), 0)[:, None]
        )
        there = heard_there(slow, line)
        self.assertEqual(
            (there[90:110].max(), there[:70].min(), there[130:].min()), (0, 1, 1)
        )

    def test_a_line_is_never_put_where_there_is_none(self) -> None:
        line = tone(1500.0, 0.004) * ((AT % 6 < 2.4) | (AT < 6))[:, None]
        heard = gliding() + hiss(1e-4, 9) + line
        taken, named = standing_lines(heard, rests(), HOP, RATE)
        self.assertEqual([round(found.hertz) for found in named], [1500])

        def near(wave, first, last):
            return 10 * np.log10(
                np.square(
                    np.abs(
                        np.fft.rfft(
                            wave[round(first * RATE) : round(last * RATE), 0]
                            * np.hanning(round(last * RATE) - round(first * RATE))
                        )
                    )
                )[round(1495 * (last - first)) : round(1505 * (last - first))].sum()
                + 1e-12
            )

        self.assertLess(near(taken, 9.4, 11.4), near(line, 3, 5) - 12)
        self.assertGreater(near(taken, 3, 5), near(line, 3, 5) - 1.5)

    def test_a_named_whistle_goes_while_it_sounds_and_is_not_put_in_the_rests(
        self,
    ) -> None:
        line = tone(1500.0, 0.004) * (AT % 6 >= 2.4)[:, None]
        heard = gliding() + hiss(1e-4, 10) + line
        self.assertEqual(standing_lines(heard, rests(), HOP, RATE)[1], [])
        taken, named = lines_by_name(heard, RATE, (1500.4, 3300.0))
        self.assertEqual([round(found.hertz) for found in named], [1500])
        sounds, silent = (AT % 6 > 2.7) & (AT % 6 < 5.7), (AT % 6 > 0.5) & (
            AT % 6 < 1.9
        )
        self.assertLess(db((taken - line)[sounds]), db(line[sounds]) - 10)
        self.assertLess(db(taken[silent]), db(line[sounds]) - 20)
        shut = np.concatenate(
            [np.zeros((40 * RATE, 1)), heard, np.zeros((40 * RATE, 1))]
        )
        taken = lines_by_name(shut, RATE, (1500.4,))[0]
        self.assertLess(
            db((taken[40 * RATE : -40 * RATE] - line)[sounds]), db(line[sounds]) - 10
        )
        self.assertEqual(np.abs(taken[: 39 * RATE]).max(), 0)

    def test_a_named_whistle_is_taken_at_the_level_it_has_at_each_moment(self) -> None:
        jumps = np.convolve(
            np.where(AT % 1.3 < 0.5, 1.8, 0.7),
            np.hanning(4410) / np.hanning(4410).sum(),
            "same",
        )
        line = tone(4242.0, 0.003) * jumps[:, None]
        note = tone(4249.0, 0.03) * ((AT > 12) & (AT < 13))[:, None]
        taken = lines_by_name(
            gliding() + hiss(1e-4, 11) + line + note, RATE, (4242.0,)
        )[0]
        for first in np.arange(1, 11, 0.4):
            here = (first <= AT) & (first + 0.4 > AT)
            self.assertLess(db((taken - line)[here]), db(line[here]) - 12)
        over = (AT > 12.2) & (AT < 12.8)
        self.assertLess(db(taken[over]), db(note[over]) - 8)

    def test_a_hum_that_swells_under_the_voice_goes_whole(self) -> None:
        swells = 1 + 3 * np.convolve(
            (AT % 6 >= 2.6) * (np.sin(2 * np.pi * 1.5 * AT) > 0),
            np.hanning(4410) / np.hanning(4410).sum(),
            "same",
        )
        hum = tone(100.2, 0.004) * swells[:, None]
        heard = gliding() + hiss(1e-4, 7) + hum
        taken, told = steady_cut(heard, RATE)
        self.assertEqual([round(hertz) for hertz in told["lines_hz"]], [100])

        def lows(wave):
            return np.square(
                np.abs(
                    np.fft.rfft(
                        wave[round(8.8 * RATE) : round(11.7 * RATE), 0]
                        * np.hanning(round(11.7 * RATE) - round(8.8 * RATE))
                    )
                )
            )[round(80 * 2.9) : round(120 * 2.9)].sum()

        self.assertLess(10 * np.log10(lows(heard - taken) / lows(hum)), -15)

    def test_a_hum_swells_as_a_whole_and_a_low_note_on_one_of_its_lines_is_the_voice(
        self,
    ) -> None:
        for whole in (False, True):
            swells = (
                1
                + 3
                * np.convolve(
                    (AT % 6 >= 3.2) & (AT % 6 < 4.4),
                    np.hanning(4410) / np.hanning(4410).sum(),
                    "same",
                )[:, None]
            )
            lines = (tone(58.45, 0.004) + tone(117.1, 0.001)) * (swells if whole else 1)
            low = 0 if whole else tone(117.4, 0.008) * (swells - 1) / 3
            taken, named = standing_lines(
                gliding() + hiss(1e-5, 11) + lines + low, rests(), HOP, RATE, 200.0
            )
            self.assertEqual(sorted(round(line.hertz) for line in named), [58, 117])
            for first in (9.3, 15.3, 21.3):
                part = slice(round(first * RATE), round((first + 1) * RATE))
                self.assertLess(
                    db((taken - lines)[part]), db(lines[part]) - (10 if whole else 4)
                )

    def test_a_voice_without_lines_loses_nothing(self) -> None:
        taken, named = standing_lines(gliding() + hiss(1e-3, 2), rests(), HOP, RATE)
        self.assertEqual(named, [])
        self.assertEqual(np.abs(taken).max(), 0)

    def test_a_tone_that_stops_or_dies_in_the_rests_is_no_line(self) -> None:
        once = tone(700.0, 0.01) * (AT < 1.2)[:, None]
        rings = tone(900.0, 0.02) * np.exp(-(AT % 6) / 0.25)[:, None]
        _, named = standing_lines(
            gliding() + hiss(1e-4, 3) + once + rings, rests(), HOP, RATE
        )
        self.assertEqual(named, [])


class Turning(unittest.TestCase):
    def test_the_turning_is_read_over_the_whole_song_and_not_from_step_to_step(
        self,
    ) -> None:
        count, drawn = 4000, np.random.default_rng(61)
        inside = np.isin(np.arange(count) // 200, (0, 7, 8, 15, 19))
        blurred = (
            np.convolve(
                drawn.normal(size=count + 8) + 1j * drawn.normal(size=count + 8),
                np.ones(9) / 3,
                "valid",
            )
            * 0.3
        )
        slow = (
            np.exp(2j * np.pi * 0.004 * STEP_S * np.arange(count))
            * np.exp(1j * np.sin(np.arange(count) / 900) / 20)
            + blurred
        )
        turn = turn_of(tensor(slow[:, None]), tensor(inside))
        self.assertLess(abs(turn / (2 * np.pi * STEP_S) - 0.004), 0.0005)
        _wave, sure = straight_wave(slow[:, None], inside)
        self.assertGreater(sure.min(), 0.9)

    def test_a_steady_tone_is_gone_from_the_short_gaps_of_the_singing(self) -> None:
        drawn, at = np.random.default_rng(63), np.arange(90 * RATE) / RATE
        whine = 1e-3 * np.sin(2 * np.pi * 9000.002 * at + 0.4)[:, None]
        sings = ((at > 10) & (at < 38) | (at > 48) & (at < 78)) & (at % 0.8 > 0.2)
        voice = (
            4e-3
            * np.sin(2 * np.pi * (9000.3 * at + 0.2 * np.sin(2 * np.pi * 0.21 * at)))
            * sings
        )[:, None]
        audio = whine + voice + 5e-3 * drawn.normal(size=(len(at), 1))
        rest = (
            np.interp(
                np.arange(0, len(at), HOP),
                np.arange(len(at)),
                (at < 9.8) | ((at > 38.2) & (at < 47.8)) | (at > 78.2),
            )
            > 0.5
        )
        lines, named = standing_lines(audio, rest.astype(float), HOP, RATE)
        self.assertTrue(any(abs(line.hertz - 9000) < 0.1 for line in named))
        self.assertLess(db((whine - lines)[(at > 11) & (at < 77)]) - db(whine), -29)


class Gates(unittest.TestCase):
    def test_a_gate_that_shuts_on_an_open_noise_is_found(self) -> None:
        shut = (AT % 6 >= 0.8) & (AT % 6 < 2.4)
        noise = hiss(1e-3, 4) * np.where(shut, 0.12, 1)[:, None]
        found = gates.gates_of(gliding() + noise, RATE)
        self.assertGreaterEqual(len(found), 3)
        for gate in found:
            self.assertAlmostEqual(gate.shuts_s % 6, 0.8, delta=0.1)
            self.assertAlmostEqual(gate.falls_db, 18.4, delta=2)
        floor = gates.open_floor(nf.power_of(gliding() + noise), found[0], RATE)
        closed = gates.shut_at(noise, floor, RATE)
        self.assertGreater(closed[shut & (AT % 6 > 1) & (AT % 6 < 2.2)].mean(), 0.98)
        self.assertLess(closed[AT % 6 > 2.6].mean(), 0.02)

    def test_puffs_of_breath_of_their_own_kind_are_no_gate(self) -> None:
        audio = hiss(1e-4, 7) + gliding()
        spectrum, hertz = np.fft.rfft(hiss(1e-3, 8)[:, 0]), np.fft.rfftfreq(
            len(AT), 1 / RATE
        )
        for number, (tilt, loud) in enumerate(((0.0, 1.5), (0.3, 0.5), (-0.3, 0.3))):
            puff = (
                np.fft.irfft(
                    spectrum * (np.maximum(hertz, 100) / 1000) ** -tilt, len(AT)
                )
                * loud
            )
            audio[:, 0] += puff * ((6 * number + 0.8 <= AT) & (6 * number + 1.3 > AT))
        self.assertGreater(len(gates.falls_of(audio, RATE)[0]), 1)
        self.assertEqual(gates.gates_of(audio, RATE), [])

    def test_a_long_s_or_an_open_rest_is_no_gate(self) -> None:
        hissing = (
            np.diff(hiss(0.004, 5), axis=0, prepend=0)
            * ((AT % 6 >= 0.5) & (AT % 6 < 1.2))[:, None]
        )
        self.assertEqual(gates.gates_of(gliding() + hiss(1e-3, 6) + hissing, RATE), [])


if __name__ == "__main__":
    unittest.main()
