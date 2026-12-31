# ruff: noqa: PLR2004
import itertools
import unittest

import numpy as np
import torch

from musetric_toolkit.denoise_audio import noise_floor as nf
from musetric_toolkit.denoise_audio import straight
from musetric_toolkit.denoise_audio.cells import at_rest, sounding
from musetric_toolkit.denoise_audio.editions.steady_cut_576061 import (
    HOP,
    cut_by_floor,
    lines_as_beside,
    low_end_of_a_sound,
    over_the_sway,
    steady_cut,
)
from musetric_toolkit.denoise_audio.lone_lips import without_lone_lips
from musetric_toolkit.denoise_audio.moved_lines import HOP as MOVED_HOP
from musetric_toolkit.denoise_audio.moved_lines import Moved
from musetric_toolkit.denoise_audio.rest_floor import (
    noise_in_the_rests,
    not_from_breaths,
    room_grown_louder,
)
from musetric_toolkit.denoise_audio.standing_lines import Line
from musetric_toolkit.denoise_audio.steady_cut import (
    EVEN_FROM_HZ,
    JOIN,
    LONG,
    LOOKS,
    TONES_TO_HZ,
    as_loud_as_in_the_rests,
    evenly,
    held_in_longer_windows,
    in_bands,
    lines_that_drift,
    lines_through_the_notes,
    lows_by_themselves,
    never_louder,
    no_louder_than_the_rests,
    not_with_the_voice,
    only_the_room,
    path_near,
    rests_of,
    rings_on,
    rings_out,
    share_taken,
    sounding_above,
    stretches_of,
    taken_from,
    takens_of,
    tones_as_beside,
    whine_of,
    without_clicks,
    without_dying_tones,
    without_islands,
)
from musetric_toolkit.denoise_audio.tensors import array, fade, tensor
from musetric_toolkit.denoise_audio.whole_sounds import (
    LOOK_DEEP,
    RINGS_DB_S,
    Sounds,
    best_way,
    grown,
    rung_out,
    whole_sounds,
)
from musetric_toolkit.stem_sources.clean.lowest_moments import floor_by_lowest, thirds
from musetric_toolkit.stem_sources.clean.tones_in_noise import (
    power_by,
    tones_over_the_noise,
)

RATE = 44100


def hiss(seconds: float, level: float, seed: int) -> np.ndarray:
    return level * np.random.default_rng(seed).normal(size=(int(seconds * RATE), 1))


def sung(seconds: float) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    tone = sum(0.1 / n * np.sin(2 * np.pi * 220 * n * at) for n in range(1, 13))
    return (tone * (at % 6 >= 3))[:, None]


def level_db(wave: np.ndarray, first: float, last: float) -> float:
    piece = wave[int(first * RATE) : int(last * RATE), 0] * np.hanning(
        int(last * RATE) - int(first * RATE)
    )
    power, hertz = np.abs(np.fft.rfft(piece)) ** 2, np.fft.rfftfreq(
        len(piece), 1 / RATE
    )
    return 10 * np.log10(power[(hertz > 3500) & (hertz < 9000)].mean())


def at_line(wave: np.ndarray, hertz: float, first: float, last: float) -> float:
    piece = wave[int(first * RATE) : int(last * RATE), 0]
    power, tones = np.abs(
        np.fft.rfft(piece * np.hanning(len(piece)))
    ) ** 2, np.fft.rfftfreq(len(piece), 1 / RATE)
    return 10 * np.log10(power[np.abs(tones - hertz) < 12].sum())


class SteadyCut(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.noise = hiss(24, 1e-3, 1)
        cls.heard = sung(24) + cls.noise
        cls.taken, cls.told = steady_cut(cls.heard, RATE)

    def test_it_takes_as_much_under_the_singing_as_in_the_rests(self) -> None:
        self.assertGreater(self.told["floor_known_s"], 20)
        for first, last in ((6.3, 8.7), (9.3, 11.7)):
            self.assertAlmostEqual(
                level_db(self.taken, first, last),
                level_db(self.noise, first, last),
                delta=3,
            )

    def test_no_tone_of_the_voice_stands_over_the_noise(self) -> None:
        told = tones_over_the_noise(self.taken, self.heard, RATE)
        self.assertLessEqual(told["worst_db"], 0)

    def test_the_noise_under_the_singing_has_few_holes(self) -> None:
        cut, noise = nf.power_of(self.taken)[300:380], nf.power_of(self.noise)[300:380]
        self.assertLess((cut < noise.mean(0) / 10)[:, 14:370].mean(), 0.14)

    def test_rumble_goes_whole_under_the_singing_and_a_thump_stays(self) -> None:
        at = np.arange(24 * RATE) / RATE
        steps = np.random.default_rng(5).normal(size=24 * RATE)
        spectrum, hertz = np.fft.rfft(steps), np.fft.rfftfreq(24 * RATE, 1 / RATE)
        rumble = (
            np.fft.irfft(spectrum * ((hertz > 22) & (hertz < 38)), 24 * RATE)
            * np.where(at % 6 >= 3, 0.3, 0.1)
        )[:, None]
        thump = (
            0.3 * np.sin(2 * np.pi * 35 * at) * np.exp(-(((at - 10.5) / 0.05) ** 2))
        )[:, None]
        heard = sung(24) + hiss(24, 1e-3, 6) + rumble + thump
        taken, _ = steady_cut(heard, RATE)

        def lows(wave, first, last):
            return np.square(
                np.abs(
                    np.fft.rfft(
                        wave[int(first * RATE) : int(last * RATE), 0]
                        * np.hanning(int(last * RATE) - int(first * RATE))
                    )
                )[round(22 * (last - first)) : round(38 * (last - first))]
            ).sum()

        self.assertLess(lows(heard - taken, 15.5, 17.5), 0.1 * lows(rumble, 15.5, 17.5))
        self.assertGreater(
            lows(heard - taken, 10.2, 10.8), 0.4 * lows(thump, 10.2, 10.8)
        )

    def test_a_low_string_is_no_rumble_however_far_the_pitch_goes(self) -> None:
        hertz = np.arange(LONG // 2 + 1) * RATE / LONG
        floor = np.ones((60, len(hertz)), np.float32)
        power = (
            np.random.default_rng(11).gamma(2, 0.5, size=floor.shape).astype(np.float32)
        )
        power[:, round(48.5 * LONG / RATE)] *= 150

        def share(speed):
            return share_taken(
                power,
                floor,
                np.zeros(60),
                hertz,
                in_bands(power, floor, hertz),
                LOOKS[LONG],
                np.repeat(hertz[None] * speed, 60, 0),
                np.zeros_like(floor),
            )[10:50, round(48.5 * LONG / RATE)].mean()

        self.assertGreater(share(1.0), 0.8)
        self.assertLess(share(2.0), share(1.0) / 2)

    def test_the_rests_are_left_empty_and_the_parts_add_up(self) -> None:
        rest = slice(int(6.3 * RATE), int(8.7 * RATE))
        self.assertLess(
            np.square(self.heard - self.taken)[rest].mean(),
            0.02 * np.square(self.noise)[rest].mean(),
        )
        self.assertTrue(
            np.array_equal(np.round(self.taken * nf.FULL_24) / nf.FULL_24, self.taken)
        )

    def test_where_no_rest_tells_the_noise_nothing_is_taken(self) -> None:
        shut = np.where(
            np.arange(24 * RATE)[:, None] % (6 * RATE) >= 3 * RATE,
            sung(24) + hiss(24, 1e-3, 2),
            0,
        )
        taken, told = steady_cut(shut, RATE)
        self.assertEqual(told["floor_known_s"], 0)
        self.assertEqual(np.abs(taken).max(), 0)

    def test_noise_that_swells_with_the_syllables_is_held_and_a_steady_one_stays(
        self,
    ) -> None:
        hertz, chance = np.arange(JOIN // 2 + 1) * RATE / JOIN, np.random.default_rng(7)
        steady = chance.exponential(size=(1200, len(hertz))).astype(np.float32)
        swells = steady * np.where(np.arange(1200) % 40 < 20, 1, 0.3)[:, None].astype(
            np.float32
        )
        floor, sung, band = (
            np.ones_like(steady),
            np.zeros(1200),
            (hertz > 300) & (hertz < 3000),
        )

        def after(power):
            return (
                power * np.square(not_with_the_voice(power, floor, sung, hertz, RATE))
            )[100:-100][:, band]

        self.assertGreater(after(steady).mean(), 0.75)
        rows = after(swells)
        loud = np.arange(100, 1100) % 40
        self.assertLess(
            rows[(loud > 5) & (loud < 15)].mean()
            / rows[(loud > 25) & (loud < 35)].mean(),
            2,
        )
        self.assertGreater(EVEN_FROM_HZ[0], 50)

    def test_rumble_goes_whole_up_to_the_lowest_note(self) -> None:
        hertz, chance = np.arange(JOIN // 2 + 1) * RATE / JOIN, np.random.default_rng(
            16
        )
        rumble = chance.exponential(size=(600, len(hertz))).astype(
            np.float32
        ) * np.where(np.arange(600) % 40 < 20, 1.5, 0.3)[:, None].astype(np.float32)

        def share(lowest_hz):
            return not_with_the_voice(
                rumble, np.ones_like(rumble), np.zeros(600), hertz, RATE, 0.0, lowest_hz
            )

        low, sung = (hertz > 80) & (hertz < 130), hertz > 220
        self.assertGreater(share(220.0)[:, low].min(), 0.99)
        self.assertLess(share(0.0)[:, low].min(), 0.7)
        self.assertTrue(np.array_equal(share(220.0)[:, sung], share(0.0)[:, sung]))

    def test_a_hall_that_dies_in_every_rest_is_not_the_noise(self) -> None:
        at = np.arange(24 * RATE) / RATE
        hall = (
            0.012
            * np.sin(2 * np.pi * 220 * at)
            * np.exp(-(at % 6) / 0.45)
            * (at % 6 < 3)
        )[:, None]
        noise = hiss(24, 1e-3, 8)
        heard = sung(24) + noise + hall
        power = nf.power_of(heard)
        floors, known = noise_in_the_rests(power, *nf.floor_of(heard, RATE), RATE)
        tone = round(220 * nf.SIZE / RATE)
        self.assertTrue(known.all())

        def over_db(found):
            return 10 * np.log10(
                found[:, tone - 1 : tone + 2].mean()
                / nf.power_of(noise)[:, tone - 1 : tone + 2].mean()
            )

        self.assertLess(over_db(floors), 4)
        frames = np.arange(400)
        steady = np.random.default_rng(9).exponential(size=(400, nf.BINS))
        steady[:60, tone - 1 : tone + 2] *= 1e4
        clipped = np.minimum(steady, 8).mean(0)
        self.assertGreater(
            without_dying_tones(
                steady, frames, clipped, np.arange(nf.BINS) * RATE / nf.SIZE
            )[tone - 1 : tone + 2].min(),
            0.4,
        )

    def test_a_tone_that_rings_on_in_a_rest_stays_and_a_hum_that_comes_there_goes(
        self,
    ) -> None:
        ratio = (
            np.random.default_rng(10)
            .gamma(3, 1 / 3, size=(600, 200))
            .astype(np.float32)
        )
        ratio[:20, 99:102] *= 1e3
        ratio[20:200, 99:102] *= 8
        ratio[300:480, 49:52] *= 8
        ratio[500:, 149:152] *= 1e4
        share = rings_on(ratio, 12, 81, 8, 2.0)
        self.assertLess(share[20:160, 100].max(), 0.3)
        self.assertGreater(share[260:, 100].min(), 0.7)
        self.assertGreater(share[260:450, 150].min(), 0.7)
        self.assertGreater(share[260:, 50].min(), 0.7)

    def test_a_ringing_that_falls_in_every_rest_is_not_in_the_floor_and_a_whine_is(
        self,
    ) -> None:
        at = np.arange(24 * RATE) / RATE
        ringing = 3e-3 * np.sin(2 * np.pi * 192 * at) * 10 ** (-4 * (at % 4) / 20)
        whine = 6e-4 * np.sin(2 * np.pi * 1000 * at)
        power = nf.power_of(hiss(24, 1e-3, 34) + (ringing + whine)[:, None])
        frames = np.flatnonzero((np.arange(len(power)) * nf.HOP / RATE) % 4 < 2.6)
        mean, hertz = power[frames].mean(0), np.arange(nf.BINS) * RATE / nf.SIZE
        kept = 10 * np.log10(without_dying_tones(power, frames, mean, hertz) / mean)
        self.assertLess(kept[round(192 * nf.SIZE / RATE)], -5)
        self.assertGreater(kept[round(1000 * nf.SIZE / RATE)], -0.5)

    def test_a_note_in_the_noise_comes_down_to_its_level(self) -> None:
        at = np.arange(6 * RATE) / RATE
        note = (np.sin(2 * np.pi * 700 * at) * ((at > 2) & (at < 3)))[:, None]
        noise = hiss(6, 1e-3, 12)
        floors = np.repeat(nf.power_of(noise).mean(0)[None], 7, 0)
        held = held_in_longer_windows(
            noise + 3e-4 * note, noise + 0.1 * note, floors, RATE
        )

        def near(wave):
            return (
                np.abs(
                    np.fft.rfft(
                        wave[round(2.2 * RATE) : round(2.8 * RATE), 0]
                        * np.hanning(round(0.6 * RATE))
                    )
                )
                ** 2
            )[418:423].sum()

        self.assertLess(near(held), 0.3 * near(noise + 3e-4 * note))
        self.assertLess(
            np.square(held - noise)[4 * RATE : 5 * RATE].mean(),
            1e-6 * np.square(noise).mean(),
        )

    def test_a_tone_of_the_playing_does_not_stand_over_the_noise_beside_it(
        self,
    ) -> None:
        at, noise = np.arange(6 * RATE) / RATE, hiss(6, 1e-3, 16)
        played = ((at > 2) & (at < 3))[:, None]
        note, hum = (
            np.sin(2 * np.pi * 700 * at)[:, None] * played,
            2e-4 * np.sin(2 * np.pi * 1500 * at)[:, None],
        )
        heard = noise + hum + 0.1 * note + hiss(6, 0.02, 17) * played
        floors = np.repeat(nf.power_of(noise + hum).mean(0)[None], 7, 0)
        dark = (noise + hum) * np.where(played, 0.4, 1)
        cut = dark + 1.5e-4 * note
        left = tones_as_beside(cut, heard, floors, RATE)

        def power(wave):
            return power_by(wave, 4096)[
                round(2.2 * RATE / 512) : round(2.8 * RATE / 512)
            ].mean(0)

        beside = np.r_[30:60, 70:100]

        def over(wave):
            return 10 * np.log10(power(wave)[64:67].mean() / power(wave)[beside].mean())

        self.assertGreater(over(cut), 9)
        self.assertLess(over(left), 2)
        self.assertGreater(over(left), -4)
        self.assertGreater(power(left)[beside].mean(), 0.8 * power(cut)[beside].mean())
        self.assertLess(
            np.square(left - cut)[4 * RATE : 5 * RATE].mean(),
            1e-6 * np.square(noise).mean(),
        )

    def test_a_deep_rumble_is_no_tone_of_the_playing(self) -> None:
        at = np.arange(6 * RATE) / RATE
        spectrum = np.fft.rfft(np.random.default_rng(18).normal(size=len(at)))
        hertz = np.fft.rfftfreq(len(at), 1 / RATE)
        rumble = np.fft.irfft(spectrum * np.exp(-(((hertz - 25) / 6) ** 2)), len(at))[
            :, None
        ]
        noise = rumble + hiss(6, 1e-4, 19)
        floors = np.repeat(nf.power_of(noise).mean(0)[None], 7, 0)
        left = tones_as_beside(noise, noise, floors, RATE)
        self.assertLess(
            np.square(left - noise)[RATE : 5 * RATE].mean(),
            1e-4 * np.square(noise).mean(),
        )

    def test_a_soft_breath_ends_the_rest(self) -> None:
        noise = hiss(6, 1e-3, 20)
        spectrum = np.fft.rfft(hiss(6, 1e-3, 21)[:, 0])
        hertz = np.fft.rfftfreq(6 * RATE, 1 / RATE)
        known, floors = np.ones(7, bool), np.repeat(
            nf.power_of(noise).mean(0)[None], 7, 0
        )
        for low, high in ((5000, 14000), (2000, 4000)):
            with self.subTest(low=low):
                breath = np.fft.irfft(
                    np.where((hertz > low) & (hertz < high), spectrum, 0)
                    * np.sqrt(1.5),
                    6 * RATE,
                )[:, None]
                breath[: 3 * RATE] = breath[round(3.3 * RATE) :] = 0
                audio = noise + breath
                rest, _ = rests_of(nf.power_of(audio), floors, known, audio, RATE)

                def at(first, last, rest=rest):
                    return rest[
                        round(first * RATE / HOP) : round(last * RATE / HOP)
                    ].mean()

                self.assertLess(at(3.05, 3.25), 0.3)
                self.assertGreater(at(1, 2.8), 0.8)
                taken, _ = cut_by_floor(audio, floors, known, RATE)

                def within(wave, low=low, high=high):
                    return np.square(
                        np.abs(
                            np.fft.rfft(
                                wave[round(3.02 * RATE) : round(3.28 * RATE), 0]
                            )
                        )
                    )[round(low * 0.26) : round(high * 0.26)].sum()

                self.assertLess(within(taken), 1.7 * within(noise))
                self.assertGreater(within(audio - taken), 0.15 * within(breath))

    def test_a_line_stays_only_where_the_recording_shows_one(self) -> None:
        at, noise = np.arange(8 * RATE) / RATE, hiss(8, 1e-3, 21)
        falls = np.where(at < 2, 1, 10 ** (-(at - 2) * 40 / 20))
        note = 0.02 * np.sin(2 * np.pi * 900 * at) * falls * np.clip(at / 0.05, 0, 1)
        audio, known = noise + note[:, None], np.ones(9, bool)
        floors, rest = np.repeat(nf.power_of(noise).mean(0)[None], 9, 0), (
            at[::HOP] > 4
        ).astype(float)
        spectrum, hertz = np.fft.rfft(noise[:, 0]), np.fft.rfftfreq(len(at), 1 / RATE)
        chance = np.fft.irfft(
            np.where(np.abs(hertz - 2500) < 6, spectrum, 0), len(at)
        ) * ((at > 5) & (at < 5.4))
        taken = noise - chance[:, None]
        left = audio - evenly(
            taken,
            audio,
            floors,
            known,
            rest,
            np.where(
                np.arange(len(at) // straight.HOP + 1) * straight.HOP < 3.5 * RATE,
                900.0,
                np.inf,
            ),
            RATE,
        )

        def near(wave, middle, first, last):
            return np.square(
                np.abs(
                    np.fft.rfft(wave[:, 0] * ((at > first) & (at < last)))
                    * (np.abs(hertz - middle) < 12)
                )
            ).sum()

        self.assertLess(
            near(left, 2500, 5, 5.4), 0.02 * near(chance[:, None], 2500, 5, 5.4)
        )
        self.assertGreater(
            near(left, 900, 0.5, 2), 0.95 * near(note[:, None], 900, 0.5, 2)
        )
        self.assertLess(near(left, 900, 4.2, 5), 0.05 * near(noise, 900, 4.2, 5))

    def test_a_soft_breath_keeps_its_even_body(self) -> None:
        noise, breath = hiss(6, 1e-3, 22), hiss(6, 1.2e-3, 23)
        breath[: 3 * RATE] = breath[round(3.6 * RATE) :] = 0
        floors, rest = np.repeat(nf.power_of(noise).mean(0)[None], 7, 0), np.ones(
            6 * RATE // HOP + 1
        )
        rest[round(2.98 * RATE / HOP) : round(3.62 * RATE / HOP)] = 0
        audio = noise + breath
        holes = np.where(
            np.random.default_rng(24).random((6 * RATE // 2048 + 1, 1)) < 0.5, 1.0, 0.0
        )
        torn = audio * np.repeat(holes, 2048, 0)[: len(audio)]
        left = audio - evenly(
            torn,
            audio,
            floors,
            np.ones(7, bool),
            rest,
            np.full(len(audio) // straight.HOP + 1, np.inf),
            RATE,
        )
        power = nf.power_of(left)[
            round(3.12 * RATE / nf.HOP) : round(3.48 * RATE / nf.HOP), 100:900
        ]
        self.assertLess(
            10 * np.log10(power.mean()) - 10 * np.log10(power + 1e-20).mean(), 3.6
        )
        self.assertGreater(
            power.mean(),
            0.6
            * nf.power_of(breath)[
                round(3.12 * RATE / nf.HOP) : round(3.48 * RATE / nf.HOP), 100:900
            ].mean(),
        )

    def test_a_floor_learned_from_breaths_is_refused(self) -> None:
        at, noise, breath = (
            np.arange(20 * RATE) / RATE,
            hiss(20, 1e-4, 25),
            hiss(20, 3e-3, 26),
        )
        gaps = (at % 2.5 > 1.0) & (at % 2.5 < 1.07)
        audio, known = np.where(gaps[:, None], noise, breath), np.ones(21, bool)
        learned = np.repeat(nf.power_of(breath).mean(0)[None], 21, 0)
        floors, told, over = not_from_breaths(audio, learned, known, RATE)
        self.assertGreater(over, 20)
        self.assertLess(
            10 * np.log10(floors[told].mean() / learned.mean()) if told.any() else -99,
            -10,
        )
        right = np.repeat(nf.power_of(noise).mean(0)[None], 21, 0)
        self.assertLess(not_from_breaths(noise, right, known, RATE)[2], 7)

    def test_a_rest_named_from_elsewhere_keeps_the_breaths(self) -> None:
        at = np.arange(12 * RATE) / RATE
        breath = (
            3e-3
            * np.random.default_rng(31).normal(size=(len(at), 1))
            * (at % 3 < 1)[:, None]
        )
        growl = (at % 3 >= 1)[:, None] * 0.05 * np.sin(2 * np.pi * 90 * at)[:, None]
        audio = hiss(12, 1e-4, 32) + breath + growl
        taken, _ = steady_cut(audio, RATE, rests_beside=hiss(1, 1e-4, 33))
        self.assertGreater(
            level_db(audio - taken, 6.2, 6.8), level_db(audio, 6.2, 6.8) - 0.5
        )
        self.assertLess(
            level_db(taken, 6.2, 6.8), level_db(hiss(12, 1e-4, 32), 6.2, 6.8) + 3
        )

    def test_a_note_that_passes_over_a_hum_stays_whole(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-4, 43)
        pitch = 112 + 20 * np.clip((at - 3) / 3, 0, 1)
        turns = 2 * np.pi * np.cumsum(pitch) / RATE
        note = (
            sum(0.1 / step * np.sin(step * turns) for step in range(1, 9))
            * ((at > 3) & (at < 6))
        )[:, None]
        hum = 3e-4 * np.sin(2 * np.pi * 121 * at)[:, None]
        taken, told = steady_cut(noise + hum + note, RATE)
        self.assertIn(121, [round(one) for one in told["lines_hz"]])
        sung_there = slice(round(3.2 * RATE), round(5.8 * RATE))
        self.assertLess(
            np.square((taken - hum - noise)[sung_there]).mean(),
            1e-3 * np.square(note[sung_there]).mean(),
        )

    def test_a_whine_goes_up_to_the_very_start_of_a_loud_sound(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-5, 44)
        whine = sum(
            2e-4 * np.sin(2 * np.pi * 1000 * step * at + step) for step in range(1, 7)
        )[:, None]
        loud = hiss(10, 0.05, 45) * ((at > 5) & (at < 7))[:, None]
        taken, _ = steady_cut(noise + whine + loud, RATE)
        self.assertLess(
            level_db(noise + whine - taken, 4.6, 4.95), level_db(whine, 4.6, 4.95) - 20
        )

    def test_a_click_stays_whole_in_the_sound(self) -> None:
        noise, at = hiss(6, 1e-3, 48), round(3 * RATE)
        whole = noise.copy()
        whole[at : at + 200] += hiss(1, 6e-3, 49)[:200]
        left = without_clicks(whole, RATE)

        def power(wave, first, last):
            return np.square(wave[first:last]).mean()

        here = (at / RATE, (at + 200) / RATE)
        self.assertLess(level_db(left, *here), level_db(whole, *here) - 10)
        self.assertLess(
            power(left - whole, 0, at - 2000), 1e-3 * power(noise, 0, len(noise))
        )

    def test_a_tick_stays_in_the_noise_where_the_voice_is_shut(self) -> None:
        noise, at = hiss(6, 1e-3, 48), round(3 * RATE)
        noise[at : at + 200] += hiss(1, 6e-3, 49)[:200]
        voice = np.zeros_like(noise)
        voice[: 2 * RATE] = hiss(2, 1e-2, 50)
        left = without_clicks(
            noise, RATE, sounding(noise, noise + voice, RATE)[:, None]
        )
        self.assertLess(np.abs(left - noise)[round(2.2 * RATE) :].max(), 1e-9)

    def test_a_short_low_sound_stays_whole_too(self) -> None:
        noise, at = hiss(6, 1e-3, 51), np.arange(6 * RATE) / RATE
        knock = (
            8e-4 * np.sin(2 * np.pi * 430 * at) * np.exp(-(((at - 3) / 0.02) ** 2))
        )[:, None]
        left = without_clicks(noise + knock, RATE)
        self.assertGreater(
            at_line(noise + knock, 430, 2.95, 3.05), at_line(noise, 430, 2.95, 3.05) + 6
        )
        self.assertLess(
            at_line(left, 430, 2.95, 3.05), at_line(noise + knock, 430, 2.95, 3.05) - 4
        )

    def test_a_stroke_through_all_the_lows_leaves_the_noise_and_a_deep_one_stays(
        self,
    ) -> None:
        noise, at = hiss(8, 1e-3, 52), np.arange(8 * RATE) / RATE
        stroke = (np.sinc((at - 3) * 440) * 2e-2 - np.sinc((at - 3) * 100) * 4.5e-3)[
            :, None
        ] * (np.abs(at - 3) < 0.05)[:, None]
        deep = (
            1.5e-3 * np.sin(2 * np.pi * 45 * at) * np.exp(-(((at - 6) / 0.05) ** 2))
        )[:, None]
        left = without_clicks(noise + stroke + deep, RATE)
        for hertz in (110, 150, 200):
            self.assertLess(
                at_line(left, hertz, 2.95, 3.05),
                at_line(noise + stroke, hertz, 2.95, 3.05) - 15,
            )
        self.assertLess(
            np.abs(left - noise - deep)[round(5 * RATE) : round(7 * RATE)].max(), 2e-4
        )

    def test_a_stroke_in_a_rest_that_rises_through_all_the_lows_is_not_shut(
        self,
    ) -> None:
        at, hertz = np.arange(12 * RATE) / RATE, np.fft.rfftfreq(12 * RATE, 1 / RATE)
        surges = np.fft.irfft(
            np.fft.rfft(hiss(12, 1e-2, 95)[:, 0]) * ((hertz > 40) & (hertz < 300)),
            12 * RATE,
        ) * (1 + 1.5 * np.sin(np.pi * at / 1.5) ** 2)
        noise = surges[:, None] + hiss(12, 1e-4, 96)
        stroke = (
            2e-2
            * (np.sinc((at - 6) * 440) - np.sinc((at - 6) * 100) * 100 / 440)
            * (np.abs(at - 6) < 0.05)
        )[:, None]
        floors = np.repeat(nf.power_of(noise).mean(0)[None], 13, 0)
        audio = noise + stroke
        left = audio - only_the_room(
            noise,
            audio,
            floors,
            np.ones(12 * RATE // HOP + 1),
            np.full(12 * RATE // straight.HOP + 1, np.inf),
            RATE,
        )

        def low(wave):
            return np.square(
                np.abs(np.fft.rfft(wave[round(5.95 * RATE) : round(6.05 * RATE), 0]))
            )[6:25].sum()

        self.assertGreater(low(left), 0.2 * low(stroke))
        self.assertLess(np.abs(left[np.abs(at - 6) > 0.15]).max(), 1e-9)

    def test_the_even_gain_leaves_no_more_of_the_rumble_than_its_share(self) -> None:
        at, hertz, still, way = (
            np.arange(6 * RATE) / RATE,
            np.fft.rfftfreq(6 * RATE, 1 / RATE),
            np.arange(6 * RATE // HOP + 1) * HOP / RATE,
            np.arange(6 * RATE // straight.HOP + 1) * straight.HOP / RATE,
        )
        steady = np.fft.irfft(
            np.fft.rfft(hiss(6, 1e-2, 91)[:, 0]) * ((hertz > 35) & (hertz < 90)),
            6 * RATE,
        )[:, None] + hiss(6, 1e-4, 92)
        noise, floors = steady * (1.25 + 0.25 * np.sin(2 * np.pi * 3 * at))[
            :, None
        ], np.repeat(nf.power_of(steady).mean(0)[None], 7, 0)
        note = sum(
            0.1 / step * np.sin(2 * np.pi * 150 * step * at) for step in range(1, 9)
        ) * np.clip(np.minimum(at - 2, 5 - at) / 0.05, 0, 1)
        audio, lowest = noise + note[:, None], np.where(
            (way > 2) & (way < 5), 150.0, np.inf
        )
        left = audio - evenly(
            noise,
            audio,
            floors,
            np.ones(7, bool),
            ((still < 1.9) | (still > 5.1)).astype(float),
            lowest,
            RATE,
        )

        def low(wave):
            return 10 * np.log10(
                np.square(
                    np.abs(
                        np.fft.rfft(
                            wave[round(2.5 * RATE) : round(4.5 * RATE), 0]
                            * np.hanning(2 * RATE)
                        )
                    )
                )[70:170].sum()
            )

        self.assertLess(low(left), low(noise) - 17)

    def test_a_soft_breath_has_no_edge_at_the_border_of_two_ranges(self) -> None:
        at, noise = np.arange(12 * RATE) / RATE, hiss(12, 1e-3, 52)
        spectrum, hertz = np.fft.rfft(hiss(12, 1e-3, 53)[:, 0]), np.fft.rfftfreq(
            12 * RATE, 1 / RATE
        )
        breath = np.fft.irfft(
            spectrum * 3 * 2 ** (-np.abs(np.log2(np.maximum(hertz, 1) / 400)) * 0.7),
            12 * RATE,
        ) * np.exp(-(((at - 7) / 0.35) ** 4))
        cut, _ = steady_cut(noise + breath[:, None], RATE)
        left = (noise + breath[:, None] - cut)[
            round(6.75 * RATE) : round(7.25 * RATE), 0
        ]
        power, tones = np.abs(
            np.fft.rfft(left * np.hanning(len(left)))
        ) ** 2, np.fft.rfftfreq(len(left), 1 / RATE)
        whole = (
            np.abs(
                np.fft.rfft(
                    breath[round(6.75 * RATE) : round(7.25 * RATE)]
                    * np.hanning(len(left))
                )
            )
            ** 2
        )
        kept = [
            10
            * np.log10(
                power[(tones > low) & (tones < 1.4 * low)].sum()
                / whole[(tones > low) & (tones < 1.4 * low)].sum()
            )
            for low in (450, 640, 900, 1270)
        ]
        self.assertLess(max(-np.diff(kept)), 9)

    def test_a_faint_hum_goes_on_through_the_notes_and_a_ringing_after_a_note_does_not(
        self,
    ) -> None:
        at, noise = np.arange(16 * RATE) / RATE, hiss(16, 1e-3, 50)
        turns = 2 * np.pi * np.cumsum(1 + 0.0015 * np.sin(2 * np.pi * 0.31 * at)) / RATE
        hum = 1.6e-4 * np.sin(1945 * turns)[:, None]
        sings = at % 5 > 3
        note = (
            sum(
                0.05 / step * np.sin(2 * np.pi * 261 * step * at)
                for step in range(1, 9)
            )
            * sings
        )
        rings = (
            6e-4
            * np.sin(2 * np.pi * 455 * at)
            * np.where(sings, 0, np.exp(-(at % 5) * 2.0))
        )
        taken, _ = steady_cut(noise + hum + (note + rings)[:, None], RATE)

        def near(wave, hertz, first, last):
            return at_line(wave, hertz, first, last)

        self.assertGreater(
            near(taken, 1945, 8.3, 9.7), near(noise + hum, 1945, 8.3, 9.7) - 3
        )
        self.assertLess(
            near(taken, 1945, 8.3, 9.7), near(noise + hum, 1945, 10.5, 12.5) + 2
        )
        self.assertLess(near(taken, 455, 8.3, 9.7), near(noise, 455, 8.3, 9.7) + 3)

    def test_a_note_that_rings_into_one_rest_does_not_raise_the_hum_at_its_pitch(
        self,
    ) -> None:
        at, noise = np.arange(24 * RATE) / RATE, hiss(24, 1e-3, 54)
        turns = 2 * np.pi * np.cumsum(1 + 0.0015 * np.sin(2 * np.pi * 0.31 * at)) / RATE
        hum = 1.6e-4 * np.sin(523 * turns)
        sings = at % 6 > 4
        note = (
            sum(
                0.05 / step * np.sin(2 * np.pi * 261 * step * at)
                for step in range(1, 9)
            )
            * sings
        )
        tail = 2e-3 * np.sin(2 * np.pi * 522 * at) * ((at > 13) & (at < 13.5))
        taken, _ = steady_cut(noise + (hum + note + tail)[:, None], RATE)
        self.assertLess(
            at_line(taken, 523, 16.3, 17.7),
            at_line(noise + hum[:, None], 523, 14.2, 15.6) + 4,
        )

    def test_a_soft_breath_and_the_room_under_it_both_keep_their_power(self) -> None:
        noise, breath = hiss(8, 1e-3, 61), hiss(8, 1.2e-3, 62)
        breath[: 4 * RATE] = breath[round(4.8 * RATE) :] = 0
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 9, 0), np.ones(
            9, bool
        )
        taken, _ = cut_by_floor(noise + breath, floors, known, RATE)
        left = noise + breath - taken
        inside = slice(round(4.1 * RATE), round(4.7 * RATE))

        def level(wave):
            return 10 * np.log10(np.square(wave[inside]).mean())

        self.assertGreater(level(left), level(breath) - 1.5)
        self.assertLess(abs(level(taken) - level(noise)), 1.5)
        self.assertLess(level_db(left, 1, 3.8), level_db(noise, 1, 3.8) - 30)

    def test_a_breath_loses_no_more_than_was_allowed(self) -> None:
        noise, breath, at = (
            hiss(9, 1e-3, 81),
            hiss(9, 1e-3, 82),
            np.arange(9 * RATE) / RATE,
        )
        floors, known, inside = (
            np.repeat(nf.power_of(noise).mean(0)[None], 10, 0),
            np.ones(10, bool),
            slice(5 * RATE, round(5.7 * RATE)),
        )
        swell, hertz = np.interp(at, (5.0, 5.1, 5.6, 5.7), (0, 1, 1, 0))[
            :, None
        ], np.fft.rfftfreq(inside.stop - inside.start, 1 / RATE)

        def power(wave):
            return np.square(
                np.abs(
                    np.fft.rfft(
                        wave[inside, 0] * np.hanning(inside.stop - inside.start)
                    )
                )
            )

        for over_db, allowed_db in ((3, 3.5), (5, 1.5)):
            sound = breath * swell * np.sqrt(10 ** (over_db / 10) - 1)
            taken, _ = cut_by_floor(noise + sound, floors, known, RATE)
            left, true = power(noise + sound - taken), power(sound)
            kept = [
                10
                * np.log10(
                    left[(hertz > low) & (hertz < 2 * low)].sum()
                    / true[(hertz > low) & (hertz < 2 * low)].sum()
                )
                for low in (400, 800, 1600, 3200, 6400)
            ]
            self.assertGreater(np.mean(kept), -allowed_db, over_db)

    def test_what_stands_in_one_octave_is_the_room_and_in_many_a_sound(
        self,
    ) -> None:
        at, hertz = np.arange(12 * RATE) / RATE, np.fft.rfftfreq(12 * RATE, 1 / RATE)

        def band(seed, low, high, size):
            return (
                np.fft.irfft(
                    np.fft.rfft(hiss(12, 1e-3, seed)[:, 0])
                    * ((hertz > low) & (hertz < high)),
                    12 * RATE,
                )
                * size
            )

        def inside(first, last):
            return (at > first) & (at < last)

        noise = hiss(12, 1e-3, 63)
        surge = band(64, 300, 600, 1.3) * inside(3, 3.4)
        breath, whisper = band(65, 200, 6000, 1.3) * inside(6, 6.4), band(
            66, 3500, 12000, 1.2
        ) * inside(9, 9.2)
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 13, 0), np.ones(
            13, bool
        )
        audio = noise + (surge + breath + whisper)[:, None]
        left = (audio - cut_by_floor(audio, floors, known, RATE)[0])[:, 0]

        def level(wave, first, last):
            return 10 * np.log10(
                np.square(wave[round(first * RATE) : round(last * RATE)]).mean()
            )

        self.assertLess(level(left, 3.05, 3.35), level(surge, 3.05, 3.35) - 15)
        self.assertGreater(level(left, 6.05, 6.35), level(breath, 6.05, 6.35) - 2)
        self.assertGreater(level(left, 9.03, 9.17), level(whisper, 9.03, 9.17) - 3)

    def test_a_short_low_sound_keeps_its_lows(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-3, 67)

        def rounded(first, last):
            return np.clip(np.minimum(at - first, last - at) / 0.02, 0, 1)

        thump = 4e-3 * np.sin(2 * np.pi * 90 * at) * rounded(3, 3.12)
        knock = (
            4e-3 * np.sin(2 * np.pi * 130 * at) + 6 * hiss(10, 1e-3, 68)[:, 0]
        ) * rounded(6, 6.12)
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 11, 0), np.ones(
            11, bool
        )
        audio = noise + (thump + knock)[:, None]
        left = audio - cut_by_floor(audio, floors, known, RATE)[0]

        def low(wave, first, last):
            return 10 * np.log10(
                np.square(
                    np.abs(
                        np.fft.rfft(
                            wave[round(first * RATE) : round(last * RATE)].reshape(-1)
                        )
                    )
                )[round(60 * (last - first)) : round(180 * (last - first))].sum()
            )

        self.assertGreater(low(left, 3, 3.12), low(thump, 3, 3.12) - 3)
        self.assertGreater(low(left, 6, 6.12), low(knock, 6, 6.12) - 3)

    def test_a_room_that_surges_in_its_rests_surges_under_a_breath_too(self) -> None:
        at, seconds = np.arange(24 * RATE) / RATE, 24
        hertz = np.fft.rfftfreq(len(at), 1 / RATE)

        def band(seed, low, high):
            return np.fft.irfft(
                np.fft.rfft(hiss(seconds, 1e-3, seed)[:, 0])
                * ((hertz > low) & (hertz < high)),
                len(at),
            )

        surges = 1 + 0.7 * (np.sin(2 * np.pi * at / 3.1) > 0.3)
        room = hiss(seconds, 2e-4, 55)[:, 0] + 3 * band(56, 40, 200) * surges
        breath = 6 * band(57, 900, 6000) * ((at > 12.3) & (at < 13.3))
        note = sum(
            0.05 / step * np.sin(2 * np.pi * 330 * step * at) for step in range(1, 8)
        ) * ((at > 17) & (at < 20))
        rumble = 25 * band(58, 50, 150) * ((at > 17) & (at < 20))
        audio = (room + breath + note + rumble)[:, None]
        taken, _ = steady_cut(audio, RATE)

        def level(wave, first, last, low, high):
            return 10 * np.log10(
                np.square(
                    np.fft.irfft(
                        np.fft.rfft(wave) * ((hertz > low) & (hertz < high)), len(at)
                    )[round(first * RATE) : round(last * RATE)]
                ).mean()
            )

        left = (audio - taken)[:, 0]
        self.assertLess(
            level(left, 12.5, 13.1, 60, 150),
            level(audio[:, 0], 12.5, 13.1, 60, 150) - 12,
        )
        self.assertGreater(
            level(left, 12.5, 13.1, 1200, 5000),
            level(breath, 12.5, 13.1, 1200, 5000) - 2,
        )
        self.assertGreater(
            level(left, 17.5, 19.5, 60, 140), level(rumble, 17.5, 19.5, 60, 140) - 2
        )

    def test_a_softly_hummed_note_is_no_drifting_line(self) -> None:
        at, noise = np.arange(12 * RATE) / RATE, hiss(12, 1e-3, 41)
        hummed = 0.03 * np.sin(2 * np.pi * 130 * at) * ((at > 2) & (at < 10))
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 13, 0), np.ones(
            13, bool
        )
        drifts = 10 * np.log10(
            lines_that_drift(noise + hummed[:, None], floors, known, RATE) / floors
        )
        self.assertLess(
            drifts[:, round(100 * nf.SIZE / RATE) : round(300 * nf.SIZE / RATE)].max(),
            2,
        )

    def test_a_whine_that_comes_and_goes_is_read_from_the_rests_beside_it(self) -> None:
        at, noise = np.arange(14 * RATE) / RATE, hiss(14, 1e-3, 27)
        whine = 2.1e-4 * np.sin(2 * np.pi * 1022 * at) * ((at > 7) & (at < 13))
        sings = (at > 9) & (at < 10)
        audio = (
            noise
            + whine[:, None]
            + (sings * 0.05 * np.sin(2 * np.pi * 300 * at))[:, None]
        )
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 15, 0), np.ones(
            15, bool
        )
        drifts = 10 * np.log10(lines_that_drift(audio, floors, known, RATE) / floors)
        near, far = round(1022 * nf.SIZE / RATE), round(3000 * nf.SIZE / RATE)
        self.assertGreater(drifts[8:13, near].min(), 8)
        self.assertLess(drifts[:5, near].max(), 1)
        self.assertLess(drifts[:, far - 40 : far + 40].max(), 1)
        taken, _ = cut_by_floor(
            audio,
            floors,
            known,
            RATE,
            drifts=lines_that_drift(audio, floors, known, RATE) / floors,
        )

        def by(wave, middle, first, last):
            return np.square(
                np.abs(np.fft.rfft(wave[round(first * RATE) : round(last * RATE), 0]))
            )[
                round((middle - 8) * (last - first)) : round(
                    (middle + 8) * (last - first)
                )
            ].sum()

        self.assertLess(by(audio - taken, 1022, 11, 12), 0.02 * by(audio, 1022, 11, 12))
        self.assertGreater(by(taken, 1022, 9.2, 9.8), 0.5 * by(audio, 1022, 9.2, 9.8))

    def test_a_tone_too_loud_to_be_told_from_a_hummed_note_stays_whole_in_the_voice(
        self,
    ) -> None:
        at, noise = np.arange(14 * RATE) / RATE, hiss(14, 1e-3, 27)
        tone = 6e-4 * np.sin(2 * np.pi * 1022 * at) * ((at > 7) & (at < 13))
        audio = (
            noise
            + (tone + 0.05 * ((at > 9) & (at < 10)) * np.sin(2 * np.pi * 300 * at))[
                :, None
            ]
        )
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 15, 0), np.ones(
            15, bool
        )
        drifts = lines_that_drift(audio, floors, known, RATE) / floors
        self.assertLess(10 * np.log10(drifts[:, round(1022 * nf.SIZE / RATE)]).max(), 1)
        taken, _ = cut_by_floor(audio, floors, known, RATE, drifts=drifts)

        def by(wave, first, last):
            return np.square(
                np.abs(np.fft.rfft(wave[round(first * RATE) : round(last * RATE), 0]))
            )[round(1014 * (last - first)) : round(1030 * (last - first))].sum()

        for first, last in ((7.3, 8.7), (9.2, 9.8), (11, 12)):
            self.assertGreater(
                by(audio - taken, first, last), 0.9 * by(audio, first, last)
            )
            self.assertLess(by(taken, first, last), 0.02 * by(audio, first, last))

    def test_a_whine_goes_straight_on_under_a_partial_that_crosses_it(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-3, 28)
        whine = 1e-3 * np.sin(2 * np.pi * 1022 * at)
        pitch = np.where((at > 4) & (at < 6), 195 + 9 * (at - 4), 0)
        phase, sings = 2 * np.pi * np.cumsum(pitch) / RATE, np.clip(
            np.minimum(at - 4, 6 - at) / 0.05, 0, 1
        )
        note = sings * sum(0.05 / k * np.sin(k * phase) for k in range(1, 12))
        audio, known = noise + (whine + note)[:, None], np.ones(11, bool)
        floors = np.repeat(nf.power_of(noise + whine[:, None]).mean(0)[None], 11, 0)
        taken, _ = cut_by_floor(audio, floors, known, RATE)
        power, middle = nf.power_of(taken), round(1022 * nf.SIZE / RATE)

        def part(first, last):
            return power[
                round(first * RATE / nf.HOP) : round(last * RATE / nf.HOP)
            ].mean(0)

        rest, passing = part(1, 3), [
            part(first, first + 0.2) for first in (4.6, 4.8, 5.0, 5.2)
        ]

        def line(row):
            return 10 * np.log10(row[middle - 2 : middle + 3].sum())

        def aside(row):
            return 10 * np.log10(
                np.r_[
                    row[middle - 14 : middle - 7], row[middle + 8 : middle + 15]
                ].mean()
            )

        self.assertLess(max(abs(line(row) - line(rest)) for row in passing), 5)
        self.assertLess(max(aside(row) - aside(rest) for row in passing), 4)

    def test_a_hum_louder_than_its_floor_goes_whole_under_a_note(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-3, 35)
        hum = 0.01 * np.sin(2 * np.pi * 120 * at)
        note = (
            0.1
            * np.sin(2 * np.pi * 172 * at)
            * np.clip(np.minimum(at - 4, 6 - at) / 0.02, 0, 1)
        )
        floors = np.repeat(
            nf.power_of(noise + 0.55 * hum[:, None]).mean(0)[None], 11, 0
        )
        audio = noise + (hum + note)[:, None]
        cleaned = audio - cut_by_floor(audio, floors, np.ones(11, bool), RATE)[0]

        def by(wave):
            return np.square(
                np.abs(
                    np.fft.rfft(
                        wave[round(4.3 * RATE) : round(5.7 * RATE), 0]
                        * np.hanning(round(5.7 * RATE) - round(4.3 * RATE))
                    )
                )
            )[round(116 * 1.4) : round(124 * 1.4)].sum()

        self.assertLess(10 * np.log10(by(cleaned) / by(audio)), -9)

    def test_a_knock_stays_narrow_and_brings_no_cloud(self) -> None:
        at, noise = np.arange(8 * RATE) / RATE, hiss(8, 1e-3, 36)
        knock = hiss(8, 0.05, 37) * np.where((at > 4) & (at < 4.01), 1, 0)[:, None]
        breath = hiss(8, 4e-3, 38) * np.clip((at - 6) / 0.4, 0, 1)[:, None]
        audio, floors = noise + knock + breath, np.repeat(
            nf.power_of(noise).mean(0)[None], 9, 0
        )
        cleaned = audio - cut_by_floor(audio, floors, np.ones(9, bool), RATE)[0]
        self.assertGreater(
            np.square(cleaned[4 * RATE : round(4.01 * RATE)]).sum(),
            0.8 * np.square(knock).sum(),
        )
        for first, last in ((3.6, 3.9), (4.1, 4.4)):
            self.assertLess(
                level_db(cleaned, first, last), level_db(noise, first, last) - 12
            )
        self.assertGreater(level_db(cleaned, 6.3, 6.4), level_db(breath, 6.3, 6.4) - 3)

    def test_a_hum_takes_nothing_of_a_note_whose_pitch_was_not_found(self) -> None:
        at, noise = np.arange(10 * RATE) / RATE, hiss(10, 1e-3, 39)
        hum = 2e-4 * np.sin(2 * np.pi * 150 * at)
        note = (
            0.05
            * np.sin(2 * np.pi * 145 * at)
            * np.clip(np.minimum(at - 4, 6 - at) / 0.05, 0, 1)
        )
        audio, rest = noise + (hum + note)[:, None], (
            (at[::HOP] < 3.9) | (at[::HOP] > 6.1)
        ).astype(float)
        floors, unknown = np.repeat(nf.power_of(noise).mean(0)[None], 11, 0), np.full(
            len(at) // straight.HOP + 1, np.inf
        )
        taken = lines_through_the_notes(
            np.zeros_like(audio),
            audio,
            floors,
            np.ones(11, bool),
            rest,
            unknown,
            RATE,
            (Line(150.0, 12.0, False, 2e-8),),
        )

        def by(wave, first, last):
            return np.square(
                np.abs(
                    np.fft.rfft(
                        wave[round(first * RATE) : round(last * RATE), 0]
                        * np.hanning(round(last * RATE) - round(first * RATE))
                    )
                )
            )[round(140 * (last - first)) : round(155 * (last - first))].sum()

        self.assertLess(10 * np.log10(by(taken, 4.5, 5.5) / by(audio, 1.5, 2.5)), 6)

    def test_the_multiples_of_a_whine_are_known_by_their_family(self) -> None:
        hertz = np.arange(nf.BINS) * RATE / nf.SIZE
        floors = np.full((4, nf.BINS), 1e-9)
        for times in (1, 3, 4, 5, 7):
            floors[:, np.abs(hertz - times * 1022.7).argmin()] = 1e-6
        self.assertAlmostEqual(whine_of(floors, RATE), 1022.7, delta=2)
        self.assertAlmostEqual(
            whine_of(
                np.full((4, nf.BINS), 1e-9),
                RATE,
                tuple(Line(times * 1022.7, 20) for times in (1, 3, 4, 5)),
            ),
            1022.7,
            delta=1,
        )
        self.assertEqual(whine_of(np.full((4, nf.BINS), 1e-9), RATE), 0)

    def test_a_room_that_grows_louder_raises_the_floor_and_a_sound_does_not(
        self,
    ) -> None:
        at, noise = np.arange(12 * RATE) / RATE, hiss(12, 1e-3, 29)
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 13, 0), np.ones(
            13, bool
        )
        louder = noise * np.where(at > 6, 10 ** (4 / 20), 1)[:, None]
        rise = 10 * np.log10(
            room_grown_louder(louder, floors, known, RATE) / floors
        ).mean(1)
        self.assertLess(rise[:4].max(), 0.5)
        self.assertGreater(rise[9:12].min(), 3)
        breath = noise * np.where((at > 6) & (at < 7), 10 ** (12 / 20), 1)[:, None]
        self.assertLess(
            10
            * np.log10(room_grown_louder(breath, floors, known, RATE) / floors).max(),
            1,
        )

    def test_one_quiet_gap_is_enough_to_refuse_a_breath_as_the_floor(self) -> None:
        at, noise, breath = (
            np.arange(10 * RATE) / RATE,
            hiss(10, 1e-4, 29),
            hiss(10, 6e-4, 40),
        )
        voice = hiss(10, 0.05, 41) * ((at > 0.5) & (at < 9.2))[:, None]
        audio = noise + voice + breath * ((at < 0.2) | (at > 9.2))[:, None]
        learned = np.repeat(nf.power_of(noise + breath).mean(0)[None], 11, 0)
        floors, told, over = not_from_breaths(audio, learned, np.ones(11, bool), RATE)
        right = nf.power_of(noise).mean(0)
        self.assertGreater(over, 10)
        self.assertTrue(told.all())
        self.assertLess(
            np.abs(
                10 * np.log10(floors[:, 50:1100].mean(1) / right[50:1100].mean())
            ).max(),
            2.5,
        )

    def test_frames_beside_digital_silence_teach_no_floor(self) -> None:
        at, noise = np.arange(12 * RATE) / RATE, hiss(12, 1e-3, 30)
        audio = np.where((at % 3 < 1)[:, None], 0, noise)
        power, right = nf.power_of(audio), nf.power_of(noise).mean(0)
        floors, _ = noise_in_the_rests(
            power, np.repeat(right[None], 13, 0), np.ones(13, bool), RATE
        )
        self.assertGreater(
            10 * np.log10(floors[:, 50:1500].mean() / right[50:1500].mean()), -1
        )

    def test_a_whine_beside_digital_silence_is_cut_and_the_silence_stays_empty(
        self,
    ) -> None:
        at = np.arange(12 * RATE) / RATE
        whine = sum(
            2e-4 * np.sin(2 * np.pi * 1000 * step * at + step) for step in range(1, 7)
        )[:, None]
        audio = (hiss(12, 1e-4, 46) + whine) * (at > 2)[:, None] + hiss(
            12, 0.05, 47
        ) * ((at > 6) & (at < 8))[:, None]
        taken, _ = steady_cut(audio, RATE)
        self.assertTrue(np.isfinite(taken).all())
        self.assertLess(np.abs(taken[: round(1.5 * RATE)]).max(), 1e-6)
        self.assertLess(level_db(audio - taken, 9, 11), level_db(audio, 9, 11) - 20)

    def test_a_whistle_named_by_hand_goes_beside_digital_silence(self) -> None:
        at = np.arange(12 * RATE) / RATE
        whistle = 3e-3 * np.sin(2 * np.pi * 1009 * at)[:, None]
        audio = (hiss(12, 1e-4, 46) + whistle) * (at > 2)[:, None] + hiss(
            12, 0.05, 47
        ) * ((at > 6) & (at < 8))[:, None]
        taken, _ = steady_cut(audio, RATE, named_hz=(1009.0,))
        self.assertTrue(np.isfinite(taken).all())
        self.assertLess(np.abs(taken[: round(1.5 * RATE)]).max(), 1e-6)
        for first, last in ((6.2, 7.8), (9, 11)):
            inside = slice(round(first * RATE), round(last * RATE))
            heard, left = (
                abs(np.exp(-2j * np.pi * 1009 * at[inside]) @ wave[inside, 0])
                for wave in (audio, audio - taken)
            )
            self.assertLess(left, heard / 10)

    def test_the_noise_goes_whole_to_the_very_ends_of_a_file(self) -> None:
        noise = hiss(6, 1e-3, 31)
        floors = np.repeat(nf.power_of(noise).mean(0)[None], 7, 0)
        taken = never_louder(
            cut_by_floor(noise, floors, np.ones(7, bool), RATE)[0], noise, RATE
        )
        for ends in (slice(0, RATE // 10), slice(-RATE // 10, None)):
            self.assertLess(
                np.square((noise - taken)[ends]).mean(),
                0.02 * np.square(noise[ends]).mean(),
            )

    def test_neither_part_is_louder_than_the_recording(self) -> None:
        audio, at = hiss(4, 1e-4, 22), np.arange(4 * RATE) / RATE
        made = (
            2e-3 * np.sin(2 * np.pi * 172 * at) * np.exp(-(((at - 2) / 0.08) ** 2))
        )[:, None]
        left = never_louder(0.5 * audio + made, audio, RATE)
        near = slice(round(1.7 * RATE), round(2.3 * RATE))
        self.assertLess(
            np.square(left - 0.5 * audio)[near].sum(), 0.01 * np.square(made).sum()
        )
        self.assertLess(
            np.square(left - 0.5 * audio)[: round(1.4 * RATE)].sum(),
            0.05 * np.square(0.5 * audio)[: round(1.4 * RATE)].sum(),
        )

    def test_a_soft_scrap_stays_in_the_noise_whole_and_a_click_or_a_breath_does_not(
        self,
    ) -> None:
        step, count = 0.0116, 200
        stands, kept, sung = (
            np.full((count, 8), 0.5),
            np.zeros(count),
            np.zeros(count, bool),
        )
        for first, last, bands, times in (
            (20, 28, (6,), 1.55),
            (50, 54, (2,), 3.0),
            (80, 120, (2, 3, 4), 1.5),
            (140, 175, (6,), 1.5),
        ):
            stands[first:last, bands], kept[first:last] = times, 1
        after = without_islands(kept, stands, sung, step)
        self.assertEqual(after[20:28].max(), 0)
        self.assertEqual(after[50:54].min(), 1)
        self.assertEqual(after[80:120].min(), 1)
        self.assertEqual(after[140:175].min(), 1)
        self.assertEqual(
            without_islands(kept, stands, ~sung, step).tolist(), kept.tolist()
        )

    def test_a_note_on_the_pitch_of_a_named_line_stays_in_the_voice(self) -> None:
        at, noise = (
            np.arange(5 * RATE) / RATE,
            hiss(5, 1e-3, 41)
            + 1.5e-4 * np.sin(2 * np.pi * 150 * np.arange(5 * RATE) / RATE)[:, None],
        )
        note = (
            6e-3
            * np.sin(2 * np.pi * 150 * at)
            * np.clip(np.minimum(at - 2, 3 - at) / 0.05, 0, 1)
        )[:, None]
        audio, floors, rest = (
            noise + note,
            np.repeat(nf.power_of(noise).mean(0)[None], 6, 0),
            np.ones(len(at) // HOP + 1),
        )
        rest[round(1.9 * RATE / HOP) : round(3.1 * RATE / HOP)] = 0
        taken = evenly(
            np.zeros_like(audio),
            audio,
            floors,
            np.ones(6, bool),
            rest,
            np.full(len(audio) // straight.HOP + 1, np.inf),
            RATE,
            True,
            (Line(150.0, 12.0),),
        )

        def near(wave):
            return np.square(
                np.abs(np.fft.rfft(wave[round(2.2 * RATE) : round(2.8 * RATE), 0]))
            )[80:101].sum()

        self.assertLess(near(taken), 1e-2 * near(audio))

    def test_a_low_note_whose_end_counts_as_rest_keeps_its_ground(self) -> None:
        at, noise, still = (
            np.arange(9 * RATE) / RATE,
            hiss(9, 1e-3, 44),
            np.arange(9 * RATE // HOP + 1) * HOP / RATE,
        )
        rounded = np.clip(
            np.maximum(np.minimum(at - 3, 5 - at), np.minimum(at - 6, 7 - at)) / 0.05,
            0,
            1,
        )
        note = (
            sum(0.02 / step * np.sin(2 * np.pi * 120 * step * at) for step in (1, 2))[
                :, None
            ]
            * rounded[:, None]
        )
        way = np.arange(len(at) // straight.HOP + 1) * straight.HOP / RATE
        lowest = np.where(
            ((way > 3) & (way < 5)) | ((way > 6) & (way < 7)), 120.0, np.inf
        )
        audio, floors = noise + note, np.repeat(nf.power_of(noise).mean(0)[None], 10, 0)
        left = audio - only_the_room(
            noise,
            audio,
            floors,
            ((still < 2.9) | (still > 5.1)).astype(float),
            lowest,
            RATE,
        )

        def near(wave, first, last):
            return np.square(
                np.abs(np.fft.rfft(wave[round(first * RATE) : round(last * RATE), 0]))
            )[round(100 * (last - first)) : round(260 * (last - first))].sum()

        self.assertGreater(near(left, 3.5, 4.5), 0.9 * near(note, 3.5, 4.5))
        self.assertGreater(near(left, 6.2, 6.8), 0.9 * near(note, 6.2, 6.8))

    def test_a_low_note_dies_away_and_is_not_cut_off(self) -> None:
        opened, pitched, stands = np.zeros(60), np.arange(60) < 10, np.zeros(60)
        opened[:12], stands[:12], stands[12:22], stands[40:45] = (
            1,
            1,
            np.linspace(1, 0, 10),
            1,
        )
        after = rings_out(opened, pitched, stands)
        self.assertEqual(after[:22].tolist(), stands[:22].tolist())
        self.assertEqual(after[22:].max(), 0)
        self.assertEqual(
            rings_out(opened, np.zeros(60, bool), stands).tolist(), opened.tolist()
        )

    def test_the_last_step_keeps_the_voice_whole_to_the_very_ends_of_a_file(
        self,
    ) -> None:
        at, noise = np.arange(4 * RATE) / RATE, hiss(4, 1e-3, 38)
        audio = noise + (0.1 * np.sin(2 * np.pi * 220 * at))[:, None]
        floors, lowest = nf.power_of(noise).mean(0)[None].repeat(4, 0), np.full(
            4 * RATE // straight.HOP + 1, 220.0
        )
        taken = only_the_room(
            noise, audio, floors, np.zeros(4 * RATE // HOP + 1), lowest, RATE
        )
        self.assertLess(np.abs(taken - noise).max(), 1e-9)

    def test_the_room_under_a_note_goes_whole_and_its_lowest_partial_stays(
        self,
    ) -> None:
        at, hertz = np.arange(16 * RATE) / RATE, np.fft.rfftfreq(16 * RATE, 1 / RATE)

        def band(seed, low, high):
            return np.fft.irfft(
                np.fft.rfft(hiss(16, 1e-2, seed)[:, 0])
                * ((hertz > low) & (hertz < high)),
                len(at),
            )

        room = (
            band(101, 25, 200) * (1 + np.sin(np.pi * at / 0.7) ** 2)
            + band(102, 200, 18000) * 0.05
        )
        sings, frames = (
            np.clip(np.minimum(at - 8, 14 - at) / 0.05, 0, 1),
            np.arange(16 * RATE // straight.HOP + 1) * straight.HOP / RATE,
        )
        rest = (
            np.interp(np.arange(16 * RATE // HOP + 1) * HOP / RATE, at, sings) == 0
        ).astype(float)

        def level(wave, low, high):
            return 10 * np.log10(
                np.square(
                    np.abs(
                        np.fft.rfft(wave[9 * RATE : 13 * RATE] * np.hanning(4 * RATE))
                    )
                )[4 * low : 4 * high].sum()
            )

        for pitch in (110, 250):
            note = (
                sum(
                    0.1 / step * np.sin(2 * np.pi * pitch * step * at)
                    for step in range(1, 9)
                )
                * sings
            )
            audio, floors = (room + note)[:, None], np.repeat(
                nf.power_of(room[:, None]).mean(0)[None], 17, 0
            )
            lowest = np.where((frames > 8) & (frames < 14), float(pitch), np.inf)
            left = audio - only_the_room(
                np.zeros_like(audio), audio, floors, rest, lowest, RATE
            )
            self.assertLess(level(left[:, 0], 30, 70), level(room, 30, 70) - 25)
            self.assertGreater(
                level(left[:, 0], pitch - 10, pitch + 10),
                level(note, pitch - 10, pitch + 10) - 0.2,
            )

    def test_a_stroke_goes_to_the_voice_and_leaves_the_noise_the_level_of_the_room(
        self,
    ) -> None:
        at, hertz = np.arange(12 * RATE) / RATE, np.fft.rfftfreq(12 * RATE, 1 / RATE)
        room = np.fft.irfft(
            np.fft.rfft(hiss(12, 1e-2, 103)[:, 0]) * ((hertz > 25) & (hertz < 300)),
            len(at),
        )
        stroke = 0.02 * np.sin(2 * np.pi * 50 * at) * np.exp(-(((at - 6) / 0.04) ** 2))
        audio, moments, hop = (room + stroke)[:, None], 12 * RATE // 512 + 1, 512
        passes = (np.abs(np.arange(moments) * hop / RATE - 6) < 0.12).astype(float)
        floors, calm, unsung = (
            np.repeat(nf.power_of(room[:, None]).mean(0)[None], 13, 0),
            passes == 0,
            np.full(moments, np.inf),
        )
        left = lows_by_themselves(
            np.zeros_like(audio), audio, floors, calm, passes, unsung, hop, RATE
        )[:, 0]

        def low(wave, first, last):
            return 10 * np.log10(
                np.square(
                    np.fft.irfft(
                        np.fft.rfft(wave) * ((hertz > 30) & (hertz < 70)), len(at)
                    )[round(first * RATE) : round(last * RATE)]
                ).mean()
            )

        self.assertGreater(low(left, 5.95, 6.05), low(stroke, 5.95, 6.05) - 4)
        self.assertGreater(low(audio[:, 0] - left, 5.95, 6.05), low(room, 1, 5) - 4)
        self.assertLess(low(audio[:, 0] - left, 5.95, 6.05), low(room, 1, 5) + 4)

    def test_a_short_gap_between_clicks_and_words_is_as_empty_as_a_rest(self) -> None:
        noise, at = hiss(16, 1e-3, 71), np.arange(16 * RATE) / RATE
        clicks = sum(
            0.03 * np.exp(-np.abs(at - middle) / 0.002) * np.sin(2 * np.pi * 2500 * at)
            for middle in (7.9, 8.02, 8.14, 8.26)
        )[:, None]
        clicks += sung(16)
        taken, _ = steady_cut(noise + clicks, RATE)
        between = [
            slice(round((middle - 0.015) * RATE), round((middle + 0.015) * RATE))
            for middle in (7.96, 8.08, 8.2)
        ]
        left = np.mean(
            [
                np.square((noise + clicks - taken)[part]).mean()
                / np.square(noise[part]).mean()
                for part in between
            ]
        )
        near = np.abs(at - 8.02) < 0.004
        self.assertLess(left, 0.12)
        self.assertGreater(
            np.square((noise + clicks - taken)[near]).sum(),
            0.8 * np.square(clicks[near]).sum(),
        )

    def test_a_soft_even_sound_is_not_opened_and_shut(self) -> None:
        noise, breath = hiss(16, 1e-3, 72), hiss(16, 1e-3, 73)
        breath[: round(7 * RATE)] = breath[round(8.5 * RATE) :] = 0
        heard = noise + breath + sung(16) * (np.arange(16 * RATE) < 6 * RATE)[:, None]
        taken, _ = steady_cut(heard, RATE)
        steps = np.arange(round(7.1 * RATE), round(8.4 * RATE), 512)
        level = 10 * np.log10(
            np.array(
                [np.square((heard - taken)[at : at + 1024]).mean() for at in steps]
            )
        )
        known = 10 * np.log10(np.square(breath[steps[0] : steps[-1]]).mean())
        self.assertLess(np.quantile(level, 0.95) - np.quantile(level, 0.05), 5)
        self.assertAlmostEqual(np.median(level), known, delta=2.5)
        after = (heard - taken)[round(8.7 * RATE) : round(15 * RATE)]
        self.assertLess(np.square(after).mean(), 0.01 * np.square(noise).mean())

    def test_a_sound_too_soft_to_be_told_from_the_room_goes_as_a_whole(self) -> None:
        over = np.ones((400, 24)) * 0.98
        over[100:200] = 1.7
        over[250:258] = 1.6
        way = best_way(
            np.repeat(
                (np.log(1.45 / 1.18) * -1 + over * (1 / 1.18 - 1 / 1.45))[:, :1], 24, 1
            )
            * 8,
            9.0,
        )
        self.assertTrue(way[105:195].all())
        self.assertFalse(way[:95].any() or way[205:].any())

    def test_a_sure_sound_takes_its_own_soft_parts_along_and_no_others(self) -> None:
        sure, soft = np.zeros((300, 30), bool), np.zeros((300, 30), bool)
        sure[100:140, 10:20], soft[90:160, 6:22], soft[200:240, 8:18] = True, True, True
        whole = np.asarray(grown(tensor(sure), tensor(soft), 256 / RATE).cpu())
        self.assertTrue(whole[90:160, 6:22].all())
        self.assertFalse(whole[180:].any() or whole[:80].any())

    def test_nothing_sounds_in_the_voice_where_a_gate_is_shut(self) -> None:
        at = np.arange(16 * RATE) / RATE
        opened = np.clip(
            np.minimum(np.abs(at - 9.0), np.abs(at - 14.0)) * 200 - 40, 0, 1
        )
        heard = (
            sung(16)
            + hiss(16, 1e-3, 81)
            + (3e-3 * np.sin(2 * np.pi * 790 * at))[:, None]
        ) * opened[:, None]
        noise, _ = steady_cut(heard, RATE)
        for middle in (9.0, 14.0):
            shut = slice(round((middle - 0.17) * RATE), round((middle + 0.17) * RATE))
            self.assertLess(np.abs((heard - noise)[shut]).max(), 1e-4)

    def test_a_line_is_no_louder_under_a_note_than_in_the_rests(self) -> None:
        noise, at = hiss(24, 1e-3, 74), np.arange(24 * RATE) / RATE
        hum = 1.5e-3 * np.sin(2 * np.pi * 400 * at)[:, None]
        loud = (0.02 * np.sin(2 * np.pi * 400 * at) * (at % 6 >= 3))[:, None]
        floors = np.repeat(nf.power_of(noise + hum).mean(0)[None], 25, 0).astype(
            np.float32
        )
        rest, lowest = (np.arange(24 * RATE // HOP + 1) * HOP / RATE % 6 < 3).astype(
            float
        ), np.full(24 * RATE // straight.HOP + 1, 200.0)
        held = np.asarray(
            no_louder_than_the_rests(
                tensor((noise + hum + loud).astype(np.float32)),
                tensor((sung(24) + noise + hum + loud).astype(np.float32)),
                tensor(floors),
                rest,
                lowest,
                RATE,
            ).cpu()
        )
        self.assertLess(
            at_line(held, 400, 15.5, 17.5), at_line(noise + hum, 400, 12.5, 14.5) + 1.5
        )
        self.assertGreater(
            at_line(held, 400, 15.5, 17.5), at_line(noise + hum, 400, 12.5, 14.5) - 3
        )
        self.assertAlmostEqual(
            level_db(held, 15.5, 17.5), level_db(noise, 15.5, 17.5), delta=0.5
        )
        self.assertAlmostEqual(
            at_line(held, 400, 12.7, 14.3),
            at_line(noise + hum, 400, 12.7, 14.3),
            delta=0.5,
        )

    def test_noise_missing_under_loud_singing_is_lifted_to_the_rests_and_no_further(
        self,
    ) -> None:
        noise, at = hiss(24, 1e-3, 75), np.arange(24 * RATE) / RATE
        sings = (at % 6 >= 3)[:, None]
        floors, known = np.repeat(nf.power_of(noise).mean(0)[None], 25, 0).astype(
            np.float32
        ), np.ones(25, bool)
        lifted = np.asarray(
            as_loud_as_in_the_rests(
                tensor((noise * np.where(sings, 0.8, 1)).astype(np.float32)),
                tensor((hiss(24, 2e-2, 76) * sings + noise).astype(np.float32)),
                tensor(floors),
                known,
                RATE,
            ).cpu()
        )
        self.assertAlmostEqual(
            level_db(lifted, 9.4, 11.6), level_db(noise, 9.4, 11.6), delta=0.5
        )
        self.assertAlmostEqual(
            level_db(lifted, 12.4, 14.6), level_db(noise, 12.4, 14.6), delta=0.2
        )

    def test_a_lone_tuft_goes_though_a_faint_tail_still_touches_it(self) -> None:
        kept, stands, step_s = np.zeros(200), np.zeros(200), 0.0116
        kept[20:60], stands[20:60] = np.linspace(1, 0.08, 40), np.linspace(9, 1.1, 40)
        kept[60:70], kept[70:77], stands[70:77] = 0.08, 0.5, 1.5
        after = without_islands(kept, stands, np.zeros(200, bool), step_s)
        self.assertEqual(after[70:77].max(), 0)
        self.assertTrue(np.array_equal(after[20:55], kept[20:55]))

    def test_a_named_line_comes_down_to_what_lies_beside_it_and_a_note_there_stays(
        self,
    ) -> None:
        voice, at = hiss(12, 2e-5, 77), np.arange(12 * RATE) / RATE
        whine, note = (
            2e-4 * np.sin(2 * np.pi * 5000 * at)[:, None],
            (2e-2 * np.sin(2 * np.pi * 5003 * at) * ((at > 6) & (at < 9)))[:, None],
        )
        heard, line = voice + whine + note, Line(5000.0, 20.0, False, 2e-8)
        noise = np.asarray(
            lines_as_beside(
                tensor(np.zeros_like(heard)), tensor(heard), [line], None, RATE
            ).cpu()
        )
        self.assertLess(
            at_line(heard - noise, 5000, 2, 5), at_line(voice, 5000, 2, 5) + 4
        )
        self.assertAlmostEqual(
            at_line(heard - noise, 5000, 6.3, 8.7),
            at_line(heard, 5000, 6.3, 8.7),
            delta=0.2,
        )
        self.assertAlmostEqual(
            level_db(heard - noise, 2, 5), level_db(voice, 2, 5), delta=0.5
        )

    def test_a_knock_under_the_voice_stays_with_the_room_when_nothing_sounds_above_it(
        self,
    ) -> None:
        noise, at = hiss(8, 1e-3, 87), np.arange(8 * RATE) / RATE

        def knock(when):
            return (
                2e-2
                * np.sin(2 * np.pi * 110 * at)
                * np.exp(-(((at - when) / 0.012) ** 2))
            )[:, None]

        pop = hiss(8, 2e-2, 88) * (np.abs(at - 5) < 0.02)[:, None]
        taken, audio = (
            tensor(wave).to(torch.float32)
            for wave in (noise + knock(3) + knock(5), noise + knock(3) + knock(5) + pop)
        )
        left = np.asarray(
            without_clicks(taken, RATE, 1.0, sounding_above(taken, audio, RATE)).cpu()
        )

        def low(wave, when):
            return at_line(wave, 110, when - 0.05, when + 0.05)

        self.assertGreater(low(left, 3), low(noise + knock(3), 3) - 0.5)
        self.assertLess(low(left, 5), low(noise + knock(5), 5) - 8)

    def test_the_overtones_of_a_word_beside_a_whine_keep_their_level(self) -> None:
        voice, at = hiss(8, 2e-6, 89), np.arange(8 * RATE) / RATE
        whine = 2e-4 * np.sin(2 * np.pi * 1022 * at)[:, None]
        word = np.clip(np.minimum(at - 4, 4.6 - at) / 0.02, 0, 1) * sum(
            level * np.sin(2 * np.pi * 262 * one * at + one)
            for one, level in ((1, 0.02), (3, 3e-4), (5, 3e-4))
        )
        middles = len(at) // MOVED_HOP
        moved = Moved(
            None,
            [Line(1022.0, 20.0, False, 4e-8)],
            {},
            np.ones(middles),
            np.full(middles, 1e-4),
        )
        audio = voice + whine + word[:, None]
        left = audio - np.asarray(
            lines_as_beside(
                tensor(np.zeros_like(audio)), tensor(audio), [], moved, RATE
            ).cpu()
        )
        for overtone in (786, 1310):
            self.assertAlmostEqual(
                at_line(left, overtone, 4.05, 4.55),
                at_line(word[:, None], overtone, 4.05, 4.55),
                delta=0.5,
            )
        self.assertLess(
            at_line(left, 1022, 3.95, 3.99), at_line(whine, 1022, 3.95, 3.99) - 15
        )

    def test_an_overtone_that_crosses_a_whine_stays_with_the_note_and_the_gap_is_clean(
        self,
    ) -> None:
        voice, at = hiss(8, 2e-6, 90), np.arange(8 * RATE) / RATE
        whine = 2e-4 * np.sin(2 * np.pi * 1022 * at)[:, None]
        pitch = 2 * np.pi * np.cumsum(255.5 + 1.2 * np.sin(2 * np.pi * 5 * at)) / RATE
        inside = np.clip(np.minimum(at - 4, 5 - at) / 0.02, 0, 1)
        overtone = 1e-3 * inside * np.sin(4 * pitch)
        note = inside * sum(
            level * np.sin(step * pitch + step)
            for step, level in ((1, 0.02), (2, 4e-3), (3, 3e-4), (5, 3e-4))
        )
        middles = len(at) // MOVED_HOP
        moved = Moved(
            None,
            [Line(1022.0, 20.0, False, 4e-8)],
            {},
            np.ones(middles),
            np.full(middles, 1e-4),
        )
        audio = voice + whine + (overtone + note)[:, None]
        noise = np.asarray(
            lines_as_beside(
                tensor(np.zeros_like(audio)), tensor(audio), [], moved, RATE
            ).cpu()
        )
        brightest = max(
            at_line(noise, 1022, first, first + 0.08)
            - at_line(whine, 1022, first, first + 0.08)
            for first in np.arange(4.1, 4.8, 0.04)
        )
        self.assertLess(brightest, 3)
        self.assertGreater(
            at_line(audio - noise, 1022, 4.1, 4.9),
            at_line(overtone[:, None], 1022, 4.1, 4.9) - 3,
        )
        self.assertLess(
            at_line(audio - noise, 1022, 3.93, 3.98),
            at_line(whine, 1022, 3.93, 3.98) - 15,
        )

    def test_the_seconds_without_a_known_floor_are_told(self) -> None:
        self.assertEqual(
            stretches_of(np.array([False, True, True, False, True]), 4.6),
            [[1.0, 3.0], [4.0, 4.6]],
        )

    def test_a_named_line_goes_up_to_the_very_start_of_a_word(self) -> None:
        voice, at = hiss(8, 2e-6, 79), np.arange(8 * RATE) / RATE
        whine = 2e-4 * np.sin(2 * np.pi * 1030 * at)[:, None]
        word = (
            0.05
            * sum(
                np.sin(2 * np.pi * 210 * step * at + step) / step
                for step in range(1, 20)
            )
            * (at >= 5)
        )[:, None]
        line = Line(1030.0, 20.0, False, 2e-8)
        heard = voice + whine + word
        left = heard - np.asarray(
            lines_as_beside(
                tensor(np.zeros_like(heard)), tensor(heard), [line], None, RATE
            ).cpu()
        )
        last = slice(round(4.97 * RATE), round(4.99 * RATE))
        self.assertLess(
            np.square(left[last]).mean(), 0.05 * np.square(whine[last]).mean()
        )
        self.assertAlmostEqual(
            at_line(left, 1050, 5.05, 5.5), at_line(heard, 1050, 5.05, 5.5), delta=0.2
        )

    def test_the_low_end_of_a_breath_stays_with_its_body_and_the_rumble_alone_goes(
        self,
    ) -> None:
        count, hertz = 12 * RATE, np.fft.rfftfreq(12 * RATE, 1 / RATE)
        at, shaped = (
            np.arange(count) / RATE,
            lambda seed, low, high, level: level
            * np.fft.irfft(
                np.fft.rfft(np.random.default_rng(seed).normal(size=count))
                * ((hertz > low) & (hertz < high)),
                count,
            )[:, None],
        )
        room = hiss(12, 1e-4, 80) + shaped(81, 20, 400, 2e-3)

        def within(first, last):
            return (np.clip(np.minimum(at - first, last - at) / 0.05, 0, 1))[:, None]

        breath = (shaped(82, 60, 200, 4e-3) + shaped(83, 200, 3000, 8e-3)) * within(
            5, 5.8
        )
        gust = shaped(84, 60, 150, 4e-3) * within(8, 8.8)
        audio, floors, rest = (
            room + breath + gust,
            np.repeat(nf.power_of(room).mean(0)[None], 13, 0),
            np.ones(count // HOP + 1),
        )
        rest[round(4.9 * RATE / HOP) : round(5.9 * RATE / HOP)] = 0
        shut = tensor(audio - shaped(83, 200, 3000, 8e-3) * within(5, 5.8)).to(
            torch.float32
        )
        sound = tensor(audio).to(torch.float32)
        left = audio - np.asarray(
            low_end_of_a_sound(
                shut,
                sound,
                whole_sounds(
                    sound, tensor(floors).to(torch.float32), rest, HOP, RATE, LOOK_DEEP
                ),
                np.ones(13, bool),
                np.zeros(count // straight.HOP + 1, bool),
                rest,
                RATE,
            ).cpu()
        )

        def low(wave, first, last):
            return 10 * np.log10(
                np.square(
                    np.abs(
                        np.fft.rfft(
                            wave[round(first * RATE) : round(last * RATE), 0]
                            * np.hanning(round(last * RATE) - round(first * RATE))
                        )
                    )
                )[round(80 * (last - first)) : round(130 * (last - first)) + 1].mean()
            )

        self.assertAlmostEqual(low(left, 5.1, 5.7), low(breath, 5.1, 5.7), delta=2.5)
        self.assertLess(low(left, 8.1, 8.7), low(gust, 8.1, 8.7) - 20)

    def test_a_rumble_that_sways_is_not_taken_for_the_low_end_of_a_breath(self) -> None:
        count, hertz = 24 * RATE, np.fft.rfftfreq(24 * RATE, 1 / RATE)
        at, shaped = (
            np.arange(count) / RATE,
            lambda seed, low, high, level: level
            * np.fft.irfft(
                np.fft.rfft(np.random.default_rng(seed).normal(size=count))
                * ((hertz > low) & (hertz < high)),
                count,
            )[:, None],
        )
        rumble, body = (
            shaped(91, 20, 180, 2e-3),
            shaped(92, 200, 3000, 8e-3)
            * (np.clip(np.minimum(at - 14, 14.6 - at) / 0.05, 0, 1))[:, None],
        )
        swells = (
            10
            ** (6 * np.clip(np.minimum(at % 3 - 2, 2.6 - at % 3) / 0.05, 0, 1) / 20)[
                :, None
            ]
        )
        room = hiss(24, 1e-4, 93)
        audio, floors, rest = (
            room + rumble * swells + body,
            np.repeat(nf.power_of(room + rumble).mean(0)[None], 25, 0),
            np.ones(count // HOP + 1),
        )
        rest[round(13.9 * RATE / HOP) : round(14.7 * RATE / HOP)] = 0
        shut, sound = (tensor(wave).to(torch.float32) for wave in (audio - body, audio))
        left = audio - np.asarray(
            low_end_of_a_sound(
                shut,
                sound,
                whole_sounds(
                    sound, tensor(floors).to(torch.float32), rest, HOP, RATE, LOOK_DEEP
                ),
                np.ones(25, bool),
                np.zeros(count // straight.HOP + 1, bool),
                rest,
                RATE,
            ).cpu()
        )
        self.assertLess(
            at_line(left, 110, 14.1, 14.5),
            at_line(rumble * swells, 110, 14.1, 14.5) - 10,
        )

    def test_true_silence_after_a_loud_place_has_a_level(self) -> None:
        over = np.full((4000, 3), -60, np.float32)
        over[100:900] = np.random.default_rng(3).uniform(90, 120, (800, 3))
        gain = tensor(np.zeros_like(over))
        sways = over_the_sway(
            Sounds(256, np.array([60.0, 120.0, 240.0]), gain, gain, tensor(over)),
            np.ones(4000 * 256 // HOP + 1),
            RATE,
        )
        self.assertTrue(np.isfinite(array(sways)).all())

    def test_a_rumble_louder_than_the_breath_over_it_goes_whole_and_the_breath_stays(
        self,
    ) -> None:
        count, hertz = 24 * RATE, np.fft.rfftfreq(24 * RATE, 1 / RATE)
        at, shaped = (
            np.arange(count) / RATE,
            lambda seed, low, high, level: level
            * np.fft.irfft(
                np.fft.rfft(np.random.default_rng(seed).normal(size=count))
                * ((hertz > low) & (hertz < high)),
                count,
            )[:, None],
        )
        within = (np.clip(np.minimum(at - 14, 14.6 - at) / 0.05, 0, 1))[:, None]
        rumble, body = shaped(96, 20, 180, 4e-3), shaped(97, 200, 3000, 2e-3) * within
        room, louder = hiss(24, 2e-5, 98), rumble * (1 + 1.5 * within)
        audio, floors, rest = (
            room + louder + body,
            np.repeat(nf.power_of(room + rumble).mean(0)[None], 25, 0),
            np.ones(count // HOP + 1),
        )
        rest[round(13.9 * RATE / HOP) : round(14.7 * RATE / HOP)] = 0
        shut, sound = (
            tensor(wave).to(torch.float32)
            for wave in (audio - body - 0.1 * louder, audio)
        )
        left = audio - np.asarray(
            low_end_of_a_sound(
                shut,
                sound,
                whole_sounds(
                    sound, tensor(floors).to(torch.float32), rest, HOP, RATE, LOOK_DEEP
                ),
                np.ones(25, bool),
                np.zeros(count // straight.HOP + 1, bool),
                rest,
                RATE,
            ).cpu()
        )
        self.assertLess(
            at_line(left, 80, 14.1, 14.5), at_line(louder, 80, 14.1, 14.5) - 35
        )
        self.assertLess(
            abs(at_line(left, 1000, 14.1, 14.5) - at_line(body, 1000, 14.1, 14.5)), 1
        )

    def test_a_kept_sound_rings_out_with_a_slope(self) -> None:
        gain = np.zeros((300, 2), np.float32)
        gain[50:100] = 0.6
        rung = np.asarray(rung_out(tensor(gain), 0.005).cpu())
        self.assertTrue(np.array_equal(rung[:100], gain[:100]))
        falls = -np.diff(20 * np.log10(rung[99:160, 0]))
        self.assertTrue((np.abs(falls / (RINGS_DB_S * 0.005) - 1) < 0.02).all())

    def test_a_sound_of_the_lips_alone_in_a_rest_goes_to_the_voice(self) -> None:
        noise, at = hiss(12, 1e-3, 85), np.arange(12 * RATE) / RATE
        lips = (
            6e-3 * np.sin(2 * np.pi * 4000 * at) * np.exp(-(((at - 6) / 0.004) ** 2))
        )[:, None]
        knock = (
            6e-3 * np.sin(2 * np.pi * 90 * at) * np.exp(-(((at - 9) / 0.01) ** 2))
        )[:, None]
        floors, shut = tensor(np.repeat(nf.power_of(noise).mean(0)[None], 13, 0)).to(
            torch.float32
        ), torch.zeros((len(noise), 1), device=tensor(noise).device)

        def cut(wave):
            return np.asarray(
                without_lone_lips(
                    tensor(wave).to(torch.float32), floors, RATE, shut
                ).cpu()
            )

        left = cut(noise + lips + knock)
        self.assertLess(
            np.square(left - noise - knock)[
                round(5.98 * RATE) : round(6.02 * RATE)
            ].sum(),
            0.15 * np.square(lips).sum(),
        )
        self.assertLess(np.abs(left - noise - knock)[np.abs(at - 6) > 0.05].max(), 1e-6)
        self.assertLess(np.abs(cut(noise) - noise).max(), 1e-6)

    def test_what_strikes_all_the_time_belongs_to_the_room(self) -> None:
        noise, at = hiss(12, 1e-3, 86), np.arange(12 * RATE) / RATE
        rain = sum(
            6e-3
            * np.sin(2 * np.pi * (2500 + 700 * (one % 5)) * at)
            * np.exp(-(((at - 0.3 - 0.29 * one) / 0.004) ** 2))
            for one in range(40)
        )[:, None]
        floors, shut = tensor(np.repeat(nf.power_of(noise).mean(0)[None], 13, 0)).to(
            torch.float32
        ), torch.zeros((len(noise), 1), device=tensor(noise).device)
        left = np.asarray(
            without_lone_lips(
                tensor(noise + rain).to(torch.float32), floors, RATE, shut
            ).cpu()
        )
        self.assertLess(np.abs(left - noise - rain).max(), 1e-6)

    def test_a_note_that_passes_close_by_a_named_line_stays(self) -> None:
        voice, at = hiss(12, 2e-5, 78), np.arange(12 * RATE) / RATE
        note = (2e-2 * np.sin(2 * np.pi * 1055 * at) * ((at > 6) & (at < 9)))[:, None]
        heard, line = voice + note + 2e-4 * np.sin(2 * np.pi * 1022.8 * at)[
            :, None
        ], Line(1022.8, 20.0, False, 2e-8)
        noise = np.asarray(
            lines_as_beside(
                tensor(np.zeros_like(heard)), tensor(heard), [line], None, RATE
            ).cpu()
        )
        self.assertAlmostEqual(
            at_line(heard - noise, 1055, 6.3, 8.7),
            at_line(heard, 1055, 6.3, 8.7),
            delta=0.2,
        )

    def test_the_path_of_a_whine_is_held_beside_a_word_and_let_go_far_from_it(
        self,
    ) -> None:
        moved = Moved(
            None,
            [],
            {},
            np.array([1.01, 1.012, 1.0, 0.98, 0.98]),
            np.array([0.001, 0.0005, 0.02, 0.03, 0.03]),
        )
        middles = np.arange(5) * 0.1 * RATE
        path, off = path_near(moved, middles, np.array([0.1, 0.2, 0.4]) * RATE, RATE)
        self.assertAlmostEqual(path[1], 1.012, places=6)
        self.assertLess(off[1], 0.004)
        self.assertAlmostEqual(path[2], 0.98, places=6)
        self.assertAlmostEqual(off[2], 0.03, places=6)

    def test_the_window_from_a_table_is_the_window(self) -> None:
        wave, places, reach = (
            hiss(0.2, 1, 105),
            np.array([100.0, 1000.25, 2000.5, 3000.999]),
            np.arange(1 - straight.TAPS, straight.TAPS + 1),
        )
        for place, found in zip(places, straight.read_at(wave, places), strict=False):
            away = reach - (place - np.floor(place))
            shape = (
                np.sinc(away)
                * np.i0(
                    straight.KAISER
                    * np.sqrt(np.maximum(1 - np.square(away / straight.TAPS), 0))
                )
                / np.i0(straight.KAISER)
            )
            self.assertAlmostEqual(
                float(found[0]), float(shape @ wave[int(place) + reach, 0]), 7
            )

    def test_a_rest_that_is_shut_stays_shut_beside_a_sound_that_ends(self) -> None:
        at = np.arange(4 * RATE) / RATE
        audio = (
            hiss(4, 1e-3, 37)
            + (0.02 * np.sin(2 * np.pi * 860 * at) * (at > 1) * (at < 2))[:, None]
        )
        left = audio * ((at > 1) & (at < 2))[:, None]
        after = audio - never_louder(audio - left, audio, RATE)
        for ends in (slice(0, round(0.95 * RATE)), slice(round(2.05 * RATE), None)):
            self.assertLess(np.abs(after[ends]).max(), 1e-9)

    def test_a_rest_is_not_bent_by_the_pitch_of_the_notes_around_it(self) -> None:
        at = np.arange(6 * RATE) / RATE

        def note(hertz):
            return sum(
                0.1 / n * np.sin(2 * np.pi * hertz * n * at) for n in range(1, 13)
            )

        heard = (note(220) * (at < 2) + note(330) * (at > 4))[:, None] + hiss(
            6, 1e-3, 14
        )
        floors, known = np.repeat(
            nf.power_of(hiss(6, 1e-3, 15)).mean(0)[None], 7, 0
        ), np.ones(7)
        rest = (
            (np.arange(6 * RATE // HOP + 1) * HOP / RATE > 2.05)
            & (np.arange(6 * RATE // HOP + 1) * HOP / RATE < 3.95)
        ).astype(float)
        plain = taken_from(
            heard,
            floors,
            known,
            rest,
            RATE,
            LONG,
            1 - fade(np.arange(LONG // 2 + 1) * RATE / LONG, *TONES_TO_HZ),
        )

        def low(wave):
            return np.fft.irfft(
                np.fft.rfft(
                    wave[round(2.4 * RATE) : round(3.6 * RATE), 0]
                    * np.hanning(round(1.2 * RATE))
                )[:12000]
            )

        found = low(
            takens_of(heard, floors, known, rest, RATE, straight.evened(heard, RATE))[
                LONG
            ]
        )
        self.assertLess(
            np.square(found - low(plain)).mean(), 1e-4 * np.square(low(plain)).mean()
        )

    def test_one_loud_moment_does_not_open_a_rest(self) -> None:
        over = np.ones(60)
        over[20], over[40] = 3, 50
        rest = at_rest(over)
        self.assertEqual(rest[20], 1)
        self.assertEqual(rest[40], 0)


class LowestMoments(unittest.TestCase):
    def test_a_noise_that_is_never_alone_is_told(self) -> None:
        noise = hiss(60, 1e-3, 3)
        at = np.arange(len(noise)) / RATE
        played = sum(0.1 * np.sin(2 * np.pi * 330 * n * at) for n in range(1, 5))[
            :, None
        ]
        floor, known = floor_by_lowest(nf.power_of(noise + played), RATE)
        hertz = np.arange(nf.BINS) * RATE / nf.SIZE
        high = (hertz > 2500) & (hertz < 15000)
        self.assertTrue(known[high].all())
        self.assertAlmostEqual(
            10 * np.log10(floor[high].mean() / nf.power_of(noise)[:, high].mean()),
            0,
            delta=1,
        )

    def test_a_sound_that_swells_is_not_called_noise(self) -> None:
        at = np.arange(60 * RATE)[:, None] / RATE
        _, known = floor_by_lowest(
            nf.power_of(hiss(60, 1e-2, 4) * (1.05 + np.sin(2 * np.pi * at / 3))), RATE
        )
        self.assertFalse(known.any())

    def test_the_thirds_follow_each_other_without_holes(self) -> None:
        found = thirds(RATE)
        self.assertTrue(
            all(one.stop == other.start for one, other in itertools.pairwise(found))
        )
        self.assertTrue(all(third.stop - third.start >= 1 for third in found))


if __name__ == "__main__":
    unittest.main()
