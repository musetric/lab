# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import fixed_lines as fl
from musetric_toolkit.denoise_audio.inference import denoise
from musetric_toolkit.denoise_audio.parameters import HUM_PROFILE, SCALE

RATE = 44100
CLOCK = 1 - 15e-6
NO_OTHERS = 0.0


def times(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * RATE)) / RATE


def tone(  # noqa: PLR0913
    at: np.ndarray,
    hertz: float,
    level_db: float,
    first: float = 0.0,
    last: float = 1e9,
    falls_db_s: float = 0.0,
) -> np.ndarray:
    shape = np.clip((at - first) / 0.01, 0, 1) * np.clip((last - at) / 0.05, 0, 1)
    shape *= 10 ** ((level_db - falls_db_s * np.clip(at - first, 0, None)) / 20)
    return shape * np.sin(2 * np.pi * hertz * at + hertz)


def haze(at: np.ndarray, level_db: float, seed: int) -> np.ndarray:
    return 10 ** (level_db / 20) * np.random.default_rng(seed).normal(size=len(at))


def notes(at: np.ndarray, first: int, last: int) -> np.ndarray:
    return sum(
        tone(at, hertz, -35, begins, begins + 2.5, 6)
        for begins in range(first, last, 4)
        for hertz in (123.47, 246.94, 370.4, 987.8, 2963.0)
    )


def wandering(at: np.ndarray, hertz: float, level_db: float) -> np.ndarray:
    turns = 0.4 * np.sin(2 * np.pi * at / 50) + 0.2 * np.sin(2 * np.pi * at / 17)
    size = 10 ** ((level_db + np.sin(2 * np.pi * at / 31)) / 20)
    return size * np.sin(2 * np.pi * hertz * at + turns)


def level_db(wave: np.ndarray, first: float = 0, last: float = 1e9) -> float:
    piece = wave[round(first * RATE) : min(round(last * RATE), len(wave))]
    return float(10 * np.log10(np.square(piece).mean() + 1e-20))


def around(
    wave: np.ndarray, hertz: float, half_hz: float = 3.0
) -> tuple[np.ndarray, float]:
    size = len(wave)
    middle, width = round(hertz * size / RATE), round(half_hz * size / RATE)
    away = np.arange(-width, width + 1)
    kept = np.zeros(8 * width, complex)
    shape = np.cos(np.pi / 2 * away / (width + 0.5)) ** 2
    kept[away] = 2 * np.fft.rfft(wave)[middle + away] * shape
    return np.fft.ifft(kept) * len(kept) / size, len(kept) * RATE / size


def every_3_s(wave: np.ndarray, hertz: float) -> np.ndarray:
    slow, per_s = around(wave, hertz)
    count = round(3 * per_s)
    power = np.square(np.abs(slow[: len(slow) // count * count]))
    return 10 * np.log10(power.reshape(-1, count).mean(1) + 1e-20)


def over_the_neighbourhood(wave: np.ndarray, hertz: float) -> float:
    power = np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) ** 2
    away = np.abs(np.fft.rfftfreq(len(wave), 1 / RATE) - hertz)
    beside = np.quantile(power[(away > 0.7) & (away < 3)], 0.9)
    return float(10 * np.log10(power[away < 0.3].max() / beside))


class FixedLines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.at = at = times(60)
        cls.hum = 10 ** (-75 / 20) * np.sin(
            2 * np.pi * 119.98 * at + 0.4 * np.sin(2 * np.pi * at / 50)
        ) + sum(
            tone(at, hertz * CLOCK, level)
            for hertz, level in ((1000, -90), (3000, -96), (6000, -100))
        )
        cls.music = haze(at, -88, 2) + notes(at, 20, 40) + tone(at, 120.5, -45, 41, 45)
        cls.music += sum(
            tone(at, 117.0, -40, first, first + 2, 8) for first in range(22, 40, 4)
        )

    def test_only_the_hum_is_taken(self) -> None:
        taken, told = fl.cut(
            (self.hum + self.music)[:, None],
            RATE,
            (119.9, 1000.0, 3000.0, 6000.0),
            highest_hz=NO_OTHERS,
        )
        self.assertTrue(all(one["taken"] for one in told))
        self.assertAlmostEqual(told[1]["hertz"], 1000 * CLOCK, delta=0.004)
        left = self.hum - taken[:, 0]
        for first, last in ((1, 19), (47, 59)):
            self.assertLess(
                level_db(left, first, last), level_db(self.hum, first, last) - 15
            )
        self.assertLess(level_db(left, 20, 46), level_db(self.hum, 20, 46))
        self.assertLess(level_db(taken[:, 0], 20, 46), level_db(self.hum, 20, 46) + 1)

    def test_every_multiple_of_a_known_pitch_is_asked_for(self) -> None:
        for known, asked in (
            (
                (119.976, 1000.0 * CLOCK),
                [120, 240, 360, 480, 600, 720, 840, 960, 1000],
            ),
            ((119.976, 599.88), [120, 240, 360, 480, 600, 720, 840, 960]),
        ):
            found = fl.every_multiple(known, 1000)
            self.assertEqual([round(one) for one in found], asked)
        self.assertEqual(fl.every_multiple((2045.3,), NO_OTHERS), (2045.3,))

    def test_every_answer_is_written_down(self) -> None:
        taken, told = fl.cut(
            (self.hum + self.music)[:, None],
            RATE,
            (1000.0,),
            refused_hz=(3000.0,),
            highest_hz=4000,
        )
        self.assertEqual(
            [one["wanted_hz"] for one in told], [1000.0, 2000.0, 3000.0, 4000.0]
        )
        self.assertEqual([one["taken"] for one in told], [True, False, False, False])
        self.assertEqual(told[2]["why_not"], "fails the laid hum")
        self.assertIn(told[1]["why_not"], ("not sure", "nothing there"))
        self.assertGreater(np.abs(taken).max(), 0)

    def test_notes_beside_the_line_lose_nothing(self) -> None:
        taken, told = fl.cut(
            self.music[:, None], RATE, (119.9, 1000.0), highest_hz=NO_OTHERS
        )
        self.assertEqual([one["taken"] for one in told], [False, False])
        self.assertEqual(np.abs(taken).max(), 0)

    def test_the_lines_of_one_device_go_from_a_band(self) -> None:
        at = times(60)
        lines = {119.98: -78, 1000 * CLOCK: -94, 3000 * CLOCK: -98, 6000 * CLOCK: -100}
        band = haze(at, -90, 5) + notes(at, 12, 44)
        hum = sum(tone(at, hertz, level) for hertz, level in lines.items())
        band += hum
        audio = np.stack([band, band + haze(at, -92, 6)], 1)
        taken, told = fl.cut(audio, RATE, tuple(lines), highest_hz=NO_OTHERS)
        self.assertTrue(all(one["taken"] for one in told))
        for hertz in lines:
            for first in (4, 50):
                part = slice(first * RATE, (first + 6) * RATE)
                before, after = (
                    over_the_neighbourhood(wave[part].mean(1), hertz)
                    for wave in (audio, audio - taken)
                )
                self.assertGreater(before - after, 28, (first, hertz))
        for wave in taken.T:
            self.assertLess(level_db(wave - hum), level_db(hum) - 20)

    def test_a_line_that_sinks_alone_stays(self) -> None:
        there = np.ones((2400, 1), complex)
        sinks = there.copy()
        sinks[1000:1220] *= 0.1
        faint, heard = np.full(2400, 1e-4), np.ones(2400, bool)
        for recorded, answer in ((there, "sinks alone"), (sinks, "")):
            hum = fl.Hum(
                1000.0, recorded, faint, sinks, faint, 0 * faint, (), 0.001, False
            )
            self.assertEqual(fl.against(hum, heard), answer)

    def test_the_hum_fades_out_with_the_song(self) -> None:
        at = times(60)
        fades = np.clip((59.8 - at) / 1.6, 0, 1)
        lines = (119.97, 2999.95, 5999.9)
        hum = sum(tone(at, hertz, -70) for hertz in lines)
        audio = (hum + haze(at, -96, 7) + notes(at, 16, 40)) * fades
        taken, told = fl.cut(audio[:, None], RATE, lines, highest_hz=NO_OTHERS)
        self.assertTrue(all(one["taken"] for one in told))
        ((begins, ends),) = told[0]["fades_s"]
        self.assertTrue(57.6 < begins < 58.9 and 59.3 < ends <= 60.1, (begins, ends))
        size = round(0.3 * RATE)
        for hertz in lines:
            turning = np.hanning(size) * np.exp(-2j * np.pi * hertz * at[:size])
            for middle in (58.4, 58.8, 59.2, 59.5):
                part = slice(round(middle * RATE) - size // 2, None)
                before, after = (
                    20 * np.log10(np.abs(turning @ wave[part][:size]))
                    for wave in (audio, audio - taken[:, 0])
                )
                self.assertLess(after, before - 6, (hertz, middle))

    def test_a_hum_goes_on_under_a_stretch_of_strokes(self) -> None:
        at, hertz = times(75), 112.98
        strokes = np.where((at > 24) & (at < 50), np.exp(-(at % 0.4) / 0.05), 0)
        audio = haze(at, -90, 8) + notes(at, 8, 60)
        audio += strokes * haze(at, -38, 9)
        hum = wandering(at, hertz, -76)
        with_it, told = fl.cut(
            (audio + hum)[:, None], RATE, (hertz,), highest_hz=NO_OTHERS
        )
        without, _ = fl.cut(audio[:, None], RATE, (hertz,), highest_hz=NO_OTHERS)
        self.assertTrue(told[0]["taken"])
        self.assertEqual(np.abs(without).max(), 0)
        laid, taken, left = (
            every_3_s(wave, hertz)[1:-1]
            for wave in (hum, with_it[:, 0], hum - with_it[:, 0])
        )
        self.assertLess(np.median(left - laid), -10)
        self.assertLess((left - laid).max(), -3)
        self.assertLess(np.abs(taken - laid).max(), 4)

    def test_a_hum_goes_at_every_level_it_takes(self) -> None:
        at, hertz = times(90), 60.036
        steps = np.interp(
            at, [0, 24, 24.1, 48, 48.1, 69, 69.1, 90], [0, 0, 9] * 2 + [4] * 2
        )
        audio = wandering(at, hertz, -72) * 10 ** (steps / 20) + haze(at, -92, 10)
        audio += notes(at, 12, 80)
        taken, told = fl.cut(audio[:, None], RATE, (hertz,), highest_hz=NO_OTHERS)
        self.assertTrue(told[0]["taken"])
        before, after = (
            every_3_s(wave, hertz) for wave in (audio, audio - taken[:, 0])
        )
        for first in (12, 36, 57, 78):
            self.assertLess(after[first // 3], before[first // 3] - 12, first)
        self.assertLess((after - before)[1:-1].max(), 1)

    def test_a_multiple_does_not_break_off_in_the_song(self) -> None:
        at = times(90)
        turns = 0.5 * np.sin(2 * np.pi * at / 40)
        audio = haze(at, -90, 11) + sum(
            10 ** (level / 20) * np.sin(times_of * (2 * np.pi * 60.01 * at + turns))
            for times_of, level in ((1, -68), (6, -84))
        )
        audio += sum(
            tone(at, 366.0, -40, first, first + 1.5, 10) for first in range(30, 60, 2)
        )
        taken, told = fl.cut(
            audio[:, None], RATE, (60.01, 360.062), highest_hz=NO_OTHERS
        )
        self.assertTrue(all(one["taken"] for one in told))
        for hertz in (60.01, 360.06):
            level = every_3_s(taken[:, 0], hertz)[1:-1]
            self.assertLess(level.max() - level.min(), 6, hertz)

    def test_the_command_takes_the_last_hum_cut_unless_told_otherwise(self) -> None:
        audio = np.rint((self.hum + self.music) * SCALE) / SCALE
        rule = {"fit_hz": [1000.0], "refused_hz": [3000.0], "highest_hz": 4000}
        made = denoise(audio, RATE, "fixed_lines", parameters=rule)
        self.assertEqual(made.details["parameters"]["profile"], HUM_PROFILE)
        self.assertEqual(len(made.details["analysis"]["lines"]), 4)
        np.testing.assert_array_equal(made.estimate + made.remainder, audio)
        for wrong in (
            rule | {"profile": "b89597d9932e"},
            rule | {"highest_hz": 30000},
            rule | {"refused_hz": [0]},
            {"refused_hz": [3000.0]},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                denoise(audio, RATE, "fixed_lines", parameters=wrong)


if __name__ == "__main__":
    unittest.main()
