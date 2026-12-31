# ruff: noqa: PLR2004
import unittest

import numpy as np

from musetric_toolkit.denoise_audio import moved_lines as ml
from musetric_toolkit.denoise_audio.editions import steady_cut_576061 as sc
from musetric_toolkit.denoise_audio.tensors import array, tensor

RATE = 44100
FIRST_LINE_HZ, MOVES_UP_TO, SILENT_DB, LOUDER_DB = 1022.2, 0.09, -112, 1.5
LINES = {
    120.0: -62,
    1000.0: -80,
    2000.0: -88,
    3000.0: -88,
    4000.0: -90,
    5000.0: -92,
    7000.0: -92,
}
NOTES = [
    (0.5, 2.6, 1.0),
    (4.8, 6.0, 1.024),
    (6.25, 8.0, 0.981),
    (8.2, 10.5, 1.013),
    (10.7, 13.0, 0.99),
    (13.3, 15.5, 1.03),
    (15.7, 17.5, 0.972),
    (17.8, 19.5, 1.008),
]


def recording(
    moves: bool, faint_in_rest: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    at, factor = np.arange(20 * RATE) / RATE, np.ones(20 * RATE)
    for (first, last, one), (_, _, after) in zip(
        NOTES, [*NOTES[1:], NOTES[-1]], strict=False
    ):
        factor[(at >= first) & (at < last + 0.12)] = one
        factor[(at >= last + 0.12) & (at < last + 0.3)] = after
    factor[(at > 2.72) & (at < 4.8)] = 1.0
    turned = np.cumsum(factor if moves else np.ones_like(factor)) / RATE
    heard = {
        hertz: (
            np.where((at > 2.65) & (at < 4.8), 0.05, 1) if hertz == faint_in_rest else 1
        )
        for hertz in LINES
    }
    hums = sum(
        heard[hertz] * 10 ** (level / 20) * np.sin(2 * np.pi * hertz * turned + hertz)
        for hertz, level in LINES.items()
    )
    voice = np.zeros_like(at)
    for order, (first, last, _) in enumerate(NOTES):
        shape = np.clip(np.minimum((at - first) / 0.02, (last - at) / 0.05), 0, 1)
        voice += (
            0.05
            * shape
            * sum(
                np.sin(2 * np.pi * 220 * 2 ** (order % 5 / 12) * step * at) / step
                for step in range(1, 12)
            )
        )
    haze = 10 ** (-78 / 20) * np.random.default_rng(1).normal(size=len(at))
    rest = ((at > 2.8) & (at < 4.7)).astype(np.float32)[:: sc.HOP]
    return hums, voice, haze, rest


def level_db(wave: np.ndarray, first: float, last: float) -> float:
    return float(
        10
        * np.log10(
            np.square(wave[round(first * RATE) : round(last * RATE)]).mean() + 1e-20
        )
    )


def line_db(wave: np.ndarray, first: float, last: float, hertz: float) -> float:
    part = wave[round(first * RATE) : round(last * RATE)].mean(1)
    shape = np.hanning(len(part))
    power, at = np.square(
        np.abs(np.fft.rfft(part * shape, 1 << 17)) / (shape.sum() / 2)
    ), np.fft.rfftfreq(1 << 17, 1 / RATE)
    return float(10 * np.log10(power[np.abs(at - hertz) < 1.6 / (last - first)].max()))


class MovedLines(unittest.TestCase):
    def test_lines_that_a_pitch_correction_moved_are_followed_through_the_gaps(
        self,
    ) -> None:
        hums, voice, haze, rest = recording(True)
        found = ml.moved_lines(
            tensor((hums + voice + haze)[:, None]), tensor(rest), sc.HOP, RATE
        )
        self.assertIsNotNone(found)
        self.assertGreaterEqual(len(found.lines), 6)
        left = hums - array(found.wave)[:, 0]
        for first, last in (
            (3.0, 4.5),
            (8.05, 8.15),
            (10.55, 10.65),
            (13.05, 13.25),
            (15.55, 15.65),
        ):
            self.assertLess(
                level_db(left, first, last),
                level_db(hums, first, last) - 10,
                (first, last),
            )
        self.assertLess(
            level_db(array(found.wave)[:, 0], 0, 20), level_db(hums, 0, 20) + 1
        )

    def test_lines_that_stand_still_are_left_to_the_other_step(self) -> None:
        hums, voice, haze, rest = recording(False)
        self.assertIsNone(
            ml.moved_lines(
                tensor((hums + voice + haze)[:, None]), tensor(rest), sc.HOP, RATE
            )
        )

    def test_a_voice_without_a_hum_loses_nothing(self) -> None:
        _, voice, haze, rest = recording(True)
        self.assertIsNone(
            ml.moved_lines(tensor((voice + haze)[:, None]), tensor(rest), sc.HOP, RATE)
        )

    def test_a_multiple_that_is_faint_in_the_rests_goes_in_the_gaps(self) -> None:
        hums, voice, haze, rest = recording(True, 2000.0)
        audio = (hums + voice + haze)[:, None]
        found = ml.moved_lines(tensor(audio), tensor(rest), sc.HOP, RATE)
        self.assertIsNotNone(found)
        for first, last, factor in ((6.13, 6.24, 0.981), (13.13, 13.28, 1.03)):
            before, after = (
                line_db(wave, first, last, 2000 * factor)
                for wave in (audio, audio - array(found.wave))
            )
            self.assertLess(after, before - 6, first)

    def test_every_multiple_follows_from_the_family(self) -> None:
        shown = np.array([122.6, 1022.5, 3068.6, 4090.9, 5113.9, 7160.1])
        every = ml.with_every_multiple(shown, 9000.0)
        self.assertEqual(
            sorted(np.round(np.setdiff1d(every, shown) / 1022.75, 2)), [2, 6, 8]
        )
        unrelated = np.array([122.6, 1022.5, 3068.6, 4400.0, 5300.0])
        self.assertEqual(
            list(ml.with_every_multiple(unrelated, 9000.0)), list(unrelated)
        )


if __name__ == "__main__":
    unittest.main()
