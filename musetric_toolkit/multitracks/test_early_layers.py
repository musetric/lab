import unittest

import numpy as np

from musetric_toolkit.denoise_audio.parameters import RATE, SCALE
from musetric_toolkit.multitracks.early_layers import early_layer

SECONDS = 18
REST_S, PHRASE_S, PHRASES = 2.5, 1.0, 3


def level(sound: np.ndarray) -> float:
    return float(10 * np.log10(np.square(sound).mean() + 1e-20))


def pcm(sound: np.ndarray) -> np.ndarray:
    return np.rint(sound * SCALE) / SCALE


def melody() -> np.ndarray:
    random, at = np.random.default_rng(5), np.arange(SECONDS * RATE) / RATE
    sound = np.zeros(len(at))
    for start in np.arange(0, SECONDS - 0.5, 0.25):
        here = (at >= start) & (at < start + 0.24)
        fade = np.sin(np.pi * (at[here] - start) / 0.24)
        for hertz in random.uniform(400, 5000, 3):
            sound[here] += 0.05 * fade * np.sin(2 * np.pi * hertz * at[here])
    return sound


def noises(length: int) -> np.ndarray:
    random, piece = np.random.default_rng(9), RATE // 4
    loud = np.repeat(random.uniform(0.2, 1, length // piece + 1), piece)[:length]
    return np.convolve(random.normal(0, 0.05, length), np.ones(9) / 9, "same") * loud


def late(sound: np.ndarray, delay_s: float) -> np.ndarray:
    delay = round(delay_s * RATE)
    return np.r_[np.zeros(delay), sound[:-delay]]


class TestEarlyLayers(unittest.TestCase):
    def test_notes_are_taken_only_inside_the_stretch(self) -> None:
        band, room = melody(), np.random.default_rng(2).normal(0, 1e-5, SECONDS * RATE)
        leak = late(band, 0.02) * 0.01
        voice, both = pcm(room + leak)[:, None], np.stack([band, band], 1)
        settings = dict(model="band_notes", stretches_s=[[4.0, 14.0]], late_ms=20.0)
        less, told = early_layer(voice, both, settings)
        taken = (voice - less)[:, 0]
        inside = slice(5 * RATE, 13 * RATE)
        self.assertGreater(told["taken"], 50)
        self.assertLess(level((taken - leak)[inside]), level(leak[inside]) - 3)
        self.assertFalse(taken[: 3 * RATE].any() or taken[15 * RATE :].any())
        np.testing.assert_array_equal(less * SCALE, np.rint(less * SCALE))
        wrong = dict(settings, late_ms=-300.0)
        self.assertLess(early_layer(voice, both, wrong)[1]["taken"], told["taken"] / 2)

    def test_the_band_is_taken_from_the_voice_and_from_its_noise(self) -> None:
        at = np.arange(round(PHRASES * (REST_S + PHRASE_S) * RATE)) / RATE
        band, phrase = noises(len(at)), (at % (REST_S + PHRASE_S)) >= REST_S
        sung = 0.1 * phrase * np.sin(2 * np.pi * 300 * at)
        noise = pcm(np.random.default_rng(4).normal(0, 1e-5, len(at)))
        leak = late(band, 0.008) * 0.003
        voice, both = pcm(sung + noise + leak)[:, None], np.stack([band, band], 1)
        starts = [count * (REST_S + PHRASE_S) for count in range(PHRASES)]
        rests = [[start + 0.05, start + REST_S - 0.05] for start in starts]
        settings = dict(model="voice_band", rests_s=rests, earlier_trial_id="earlier")
        less, _ = early_layer(voice, both, settings, noise[:, None])
        rest = np.zeros(len(at), bool)
        for start, end in rests:
            rest[int((start + 0.3) * RATE) : int((end - 0.3) * RATE)] = True
        left = (less - voice)[:, 0] + leak
        self.assertLess(level(left[rest]), level(leak[rest]) - 10)
        with self.assertRaisesRegex(ValueError, "earlier trial"):
            early_layer(voice, both, settings)

    def test_bad_settings_are_refused(self) -> None:
        sound = np.zeros((RATE * 4, 1))
        good = dict(model="band_notes", stretches_s=[[1.0, 2.0]], late_ms=0.0)
        for change in (
            dict(stretches_s=[]),
            dict(stretches_s=[[1.0, 2.0], [1.5, 3.0]]),
            dict(stretches_s=[[1.0, 9.0]]),
            dict(late_ms=2000.0),
            dict(model="unknown"),
            dict(extra=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                early_layer(sound, sound, good | change)
        with self.assertRaisesRegex(ValueError, "accompaniment"):
            early_layer(sound, None, good)
        loop = dict(model="loop_return", start_s=1.0, end_s=3.0, turn_s=0.5)
        loop |= dict(sure=3, most=8, still=[])
        for change in (dict(turn_s=-0.5), dict(sure=0), dict(still=[[1.0, 5.0, [9]]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                early_layer(sound, None, loop | change)


if __name__ == "__main__":
    unittest.main()
