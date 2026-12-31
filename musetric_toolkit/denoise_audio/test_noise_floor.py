# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import noise_floor as nf

RATE = 44100


def hiss(seconds: float, level: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, level, (round(seconds * RATE), 1))


def tone(
    seconds: float, hertz: float, level: float, first: float, last: float
) -> np.ndarray:
    at = np.arange(round(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * hertz * at) * ((at >= first) & (at < last)))[
        :, None
    ]


def level(wave: np.ndarray, first: float, last: float) -> float:
    return float(
        10
        * np.log10(
            np.square(wave[round(first * RATE) : round(last * RATE)]).mean() + 1e-20
        )
    )


def sung(seconds: float, places: list[tuple[float, float]]) -> np.ndarray:
    return sum(
        tone(seconds, 220 * step, 0.1 / step, first, last)
        for first, last in places
        for step in range(1, 9)
    )


def under(wave: np.ndarray, hertz: float) -> np.ndarray:
    spectrum = np.fft.rfft(wave[:, 0])
    spectrum[np.fft.rfftfreq(len(wave), 1 / RATE) > hertz] = 0
    return np.fft.irfft(spectrum, len(wave))[:, None]


def during(
    wave: np.ndarray, places: list[tuple[float, float]], fade: float = 0.02
) -> np.ndarray:
    at = np.arange(len(wave)) / RATE
    return (
        wave
        * np.max(
            [
                np.clip(np.minimum(at - first, last - at) / fade, 0, 1)
                for first, last in places
            ],
            0,
        )[:, None]
    )


class NoiseFloor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.voice = sung(24, [(3, 6), (9, 12), (15, 18)])
        cls.noise = hiss(24, 0.001)
        cls.source = cls.voice + cls.noise
        cls.found = nf.noise_of(cls.source, RATE, -20)
        cls.left = nf.through(cls.noise, cls.found.gains)

    def test_noise_lies_on_whole_steps_and_gives_the_source_back(self) -> None:
        whole = np.round(self.source * nf.FULL_24) / nf.FULL_24
        found = nf.noise_of(whole, RATE, -20)
        self.assertTrue(
            np.array_equal(found.noise * nf.FULL_24, np.round(found.noise * nf.FULL_24))
        )
        self.assertTrue(np.array_equal((whole - found.noise) + found.noise, whole))

    def test_lows_at_their_usual_level_go_whole_and_what_comes_with_the_voice_stays(
        self,
    ) -> None:
        rumble = under(hiss(24, 0.03, 5), 60)
        thump = during(tone(24, 40, 0.05, 0, 24), [(9.5, 10.0), (16.0, 16.6)])
        gust = during(tone(24, 40, 0.05, 0, 24), [(13.2, 13.7)])
        audio = self.source + rumble + thump + gust
        found, nothing = nf.noise_of(audio, RATE, -20), np.zeros_like(audio)
        left = audio - nf.usual_lows_out(nothing, audio, found, RATE)
        for first, last in ((1, 2.5), (4, 5.5), (12.5, 14.5), (19, 23)):
            self.assertLess(
                level(under(left, 60), first, last), level(rumble, first, last) - 15
            )
        for first, last in ((9.6, 9.9), (16.1, 16.5)):
            self.assertAlmostEqual(
                level(under(left, 60), first, last),
                level(under(audio, 60), first, last),
                delta=1,
            )
        self.assertLess(
            level(left - audio + under(audio - left, 130), 0.5, 23.5),
            level(self.voice, 3, 6) - 60,
        )

    def test_lows_stay_where_no_floor_is_known(self) -> None:
        found = nf.noise_of(self.source, RATE, -20)
        found.known[:] = False
        noise = 0.5 * self.noise
        self.assertTrue(
            np.array_equal(nf.usual_lows_out(noise, self.source, found, RATE), noise)
        )

    def test_same_gains_give_the_same_samples(self) -> None:
        again = self.source - nf.through(self.source, self.found.gains)
        self.assertTrue(
            np.array_equal(np.round(again * nf.FULL_24) / nf.FULL_24, self.found.noise)
        )

    def test_pauses_fall_alike_and_are_not_cut_to_silence(self) -> None:
        falls = [
            level(self.noise, at, at + 0.5) - level(self.left, at, at + 0.5)
            for at in (0.5, 1.5, 6.5, 7.5, 12.5, 19, 21, 22)
        ]
        self.assertGreater(min(falls), 17)
        self.assertLess(max(falls), 21)

    def test_the_voice_stays(self) -> None:
        lost = self.voice - nf.through(self.voice, self.found.gains)
        self.assertLess(level(lost, 3, 18) - level(self.voice, 3, 18), -45)

    def test_a_note_in_a_pause_stays_in_the_voice(self) -> None:
        note = tone(24, 700, 0.0012, 19.5, 21)
        found = nf.noise_of(self.source + note, RATE, -20)
        taken = note - nf.through(note, found.gains)
        self.assertLess(level(taken, 19.5, 21) - level(note, 19.5, 21), -10)

    def test_every_take_has_its_own_floor(self) -> None:
        noise = np.concatenate([hiss(24, 0.001), hiss(24, 0.004, 1)])
        found = nf.noise_of(np.concatenate([self.voice, self.voice]) + noise, RATE, -20)
        left = nf.through(noise, found.gains)
        for first in (1, 7, 20, 25, 31, 44):
            self.assertGreater(
                level(noise, first, first + 1) - level(left, first, first + 1), 16
            )

    def test_digital_silence_stays_silent(self) -> None:
        source = self.source.copy()
        source[13 * RATE : 14 * RATE] = 0
        found = nf.noise_of(source, RATE, -20)
        self.assertFalse(found.noise[13 * RATE : 14 * RATE].any())

    def test_a_long_note_is_no_line_of_the_noise(self) -> None:
        self.assertEqual(
            [line for line in self.found.told["lines"] if line["db"] > -70], []
        )

    def test_a_steady_line_under_the_voice_goes(self) -> None:
        line = tone(24, 99.8, 0.003, 8, 13)
        found = nf.noise_of(self.source + line, RATE, -20)
        left = nf.through(line, found.gains)
        self.assertGreater(level(line, 9.5, 11.5) - level(left, 9.5, 11.5), 10)

    def test_a_held_note_of_the_band_is_no_line_of_the_noise(self) -> None:
        note = tone(24, 330, 0.01, 12.3, 14.7)
        found = nf.noise_of(self.source + note, RATE, -20)
        left = nf.through(note, found.gains)
        self.assertLess(level(note, 12.6, 14.4) - level(left, 12.6, 14.4), 1)

    def test_the_low_end_of_the_voice_is_not_taken_where_the_rests_are_open(
        self,
    ) -> None:
        words = np.repeat(
            np.random.default_rng(5).permutation(np.linspace(-40, 0, 80)),
            round(0.3 * RATE),
        )[:, None]
        bass = during(
            under(hiss(24, 0.05, 2) * 10 ** (words / 20), 150),
            [(3, 6), (9, 12), (15, 18)],
        )
        found = nf.noise_of(self.source + bass, RATE, -20)
        taken = under(found.noise, 150)
        for first in (3.2, 9.2, 15.2):
            self.assertLess(level(taken, first, first + 2.6) - level(taken, 19, 23), 3)

    def test_the_haze_a_gate_opens_with_the_voice_goes(self) -> None:
        places = [(1, 5), (6, 11), (12, 17), (18, 23)]
        haze = during(under(hiss(24, 0.02, 3), 160), places)
        found = nf.noise_of(
            sung(24, [(first + 0.1, last - 0.1) for first, last in places]) + haze,
            RATE,
            -20,
        )
        left = nf.through(haze, found.gains)
        self.assertGreater(
            np.median(
                [
                    level(haze, at, at + 1) - level(left, at, at + 1)
                    for at in (2, 7.5, 9, 14, 20)
                ]
            ),
            8,
        )

    def test_rests_beside_the_fade_of_a_gate_are_read(self) -> None:
        phrases = [
            (0.3, 2.2),
            (3.0, 5.2),
            (6.0, 7.8),
            (10.3, 12.2),
            (13.0, 15.2),
            (16.0, 17.8),
            (20.3, 22.2),
        ]
        noise = during(hiss(24, 0.001, 4), [(0, 8.6), (10, 18.6), (20, 24)], 0.5)
        found = nf.noise_of(sung(24, phrases) + noise, RATE, -20)
        self.assertTrue(all(take["known"] for take in found.told["takes"]))
        left = nf.through(noise, found.gains)
        for first in (2.4, 5.4, 12.4, 15.4):
            self.assertGreater(
                level(noise, first, first + 0.4) - level(left, first, first + 0.4), 12
            )

    def test_no_cell_falls_deeper_than_the_rule_lets_it(self) -> None:
        wave = self.source[:, 0]

        def no_deeper(noise):
            return nf.not_too_deep(noise[None, None], wave[None, None], RATE)[0, 0]

        half = no_deeper(0.5 * wave)
        self.assertLess(np.abs(half - 0.5 * wave).max(), 1e-9)
        kept = wave - no_deeper(np.where(np.arange(len(wave)) > 18 * RATE, wave, 0))
        rest = slice(19 * RATE, 23 * RATE)
        self.assertAlmostEqual(
            level(wave[rest, None], 0, 4) - level(kept[rest, None], 0, 4), 20, delta=0.5
        )

        def low(x):
            return level(under(x[rest, None], 60), 0, 4)

        self.assertAlmostEqual(low(wave) - low(kept), 30, delta=1.5)

    def test_the_rule_stands_at_both_ends_and_beside_the_border_of_the_network(
        self,
    ) -> None:
        rule, network = (
            sum(
                tone(24, hertz, size, 0, 24)[:, 0]
                for hertz in (60, 1000, 5700, 8000, 13000)
            )
            for size in (0.1, 0.02)
        )
        wanted = sum(
            tone(24, hertz, size, 0, 24)[:, 0]
            for hertz, size in (
                (60, 0.1),
                (1000, 0.02),
                (5700, 0.1),
                (8000, 0.02),
                (13000, 0.1),
            )
        )
        self.assertLess(
            np.abs(nf.rule_and_network(rule, network, RATE) - wanted)[RATE:-RATE].max(),
            1e-3,
        )
        self.assertLess(
            np.abs(nf.rule_and_network(rule, rule, RATE) - rule).max(), 1e-9
        )

    def test_steady_noise_passes_the_bound_and_a_breath_in_it_does_not(self) -> None:
        breath = during(hiss(24, 0.002, 5), [(20, 20.6)])
        found = nf.noise_of(self.source + breath, RATE, -20)
        gains = nf.bound_by_the_floor(self.noise + breath, found, RATE)
        self.assertGreater(
            level(nf.through(self.noise, gains), 7, 8.5) - level(self.noise, 7, 8.5),
            -0.8,
        )
        taken = level(nf.through(self.noise + breath, gains), 20.1, 20.5)
        self.assertLess(taken - level(self.noise, 7, 8.5), 1.5)
        self.assertGreater(level(self.noise + breath, 20.1, 20.5) - taken, 5)

    def test_the_two_together_take_parts_and_channels_as_the_whole(self) -> None:
        both, second = np.stack([self.source[:, 0], 0.5 * self.source[:, 0]]), np.stack(
            [self.noise[:, 0], 0.5 * self.noise[:, 0]]
        )
        found = nf.noise_of(both.T, RATE, -20)
        parts = np.stack([both - second, second])
        network, rule = np.stack([0 * second, second]), np.stack(
            [0.1 * parts[0], parts[1]]
        )
        apart = nf.the_two_together(network, rule, parts, found, RATE)
        whole = nf.the_two_together(
            network.sum(0)[None], rule.sum(0)[None], parts.sum(0)[None], found, RATE
        )
        self.assertLess(np.abs(apart.sum(0) - whole[0]).max(), 1e-9)
        self.assertLess(np.abs(whole[0, 0] - 2 * whole[0, 1]).max(), 1e-9)

    def test_a_held_low_note_of_an_instrument_stays(self) -> None:
        note = tone(24, 99.8, 0.003, 8, 13)
        found = nf.noise_of(self.source + note, RATE, -20, sings=False)
        left = nf.through(note, found.gains)
        self.assertEqual(found.told["lines"], [])
        self.assertLess(level(note, 9.5, 11.5) - level(left, 9.5, 11.5), 1)


if __name__ == "__main__":
    unittest.main()
