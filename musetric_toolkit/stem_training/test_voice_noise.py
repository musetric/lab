from __future__ import annotations

import unittest

import numpy as np

from musetric_toolkit.stem_training.voice_noise import (
    MOMENT,
    RATE,
    by_moments,
    noise_of,
    notes,
    slowed,
    trial,
)

SECONDS = 16


def sung(seconds: float, hertz: float) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    return (
        sum(np.sin(2 * np.pi * hertz * k * at) / k for k in range(1, 12))
        * 0.1
        * (1 + 0.2 * np.sin(2 * np.pi * 5 * at))
    )


def example() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    voice = np.zeros(SECONDS * RATE)
    for start in (0, 4, 8, 12):
        voice[start * RATE : start * RATE + RATE * 3 // 2] = sung(1.5, 220)
    breath = rng.standard_normal(RATE // 4) * np.hanning(RATE // 4)
    voice[int(2.2 * RATE) : int(2.2 * RATE) + len(breath)] = (
        np.diff(breath, prepend=0) * 0.004
    )
    clean = np.stack([voice, voice]).astype(np.float32)
    white = np.fft.rfft(rng.standard_normal(SECONDS * RATE))
    hertz = np.fft.rfftfreq(SECONDS * RATE, 1 / RATE)
    noise = np.fft.irfft(white / np.maximum(hertz, 30), SECONDS * RATE)
    return (clean, (noise / np.sqrt((noise**2).mean())).astype(np.float32))


class VoiceNoiseTest(unittest.TestCase):

    def test_a_quiet_voice_without_noise_is_left_alone(self) -> None:
        clean, _ = example()
        self.assertLess(np.abs(noise_of(clean)[0]).max(), 0.001)

    def test_the_noise_of_the_pauses_is_taken_and_the_breath_stays(self) -> None:
        clean, noise = example()
        told = trial(clean, noise, 40.0)
        self.assertGreater(told["noise_less_db"], 10)
        self.assertLess(told["voice_lost_db"], -40)
        self.assertGreaterEqual(told["airy_s"], 0.1)
        self.assertLess(told["airy_changed_1db"], 5)

    def test_what_is_taken_and_what_is_left_make_the_whole(self) -> None:
        clean, noise = example()
        mix = clean + noise * 0.003
        whole, parts = (
            noise_of(mix)[0],
            noise_of(mix, clean)[0] + noise_of(mix, mix - clean)[0],
        )
        self.assertLess(np.abs(whole - parts).max(), 1e-05)
        self.assertEqual(whole.shape[1] % MOMENT, mix.shape[1] % MOMENT)

    def test_an_even_breath_is_not_its_own_noise(self) -> None:
        clean, noise = example()
        breath = np.zeros(clean.shape[1], np.float32)
        air = (
            np.diff(
                np.random.default_rng(8).standard_normal(int(0.8 * RATE)), prepend=0
            )
            * 0.0015
        )
        breath[int(6.5 * RATE) : int(6.5 * RATE) + len(air)] = air
        for added in (noise * 0.0005, noise * 0.0):
            taken = noise_of(clean + breath + added, np.stack([breath] * 2))[0]
            self.assertLess((taken**2).sum(), 0.02 * 2 * (breath**2).sum())

    def test_breaths_alone_tell_no_floor(self) -> None:
        voice = np.concatenate(
            [
                sung(1.5, 220),
                np.zeros(RATE),
                np.diff(np.random.default_rng(1).standard_normal(RATE), prepend=0)
                * 0.001,
                np.zeros(RATE),
            ]
            * 5
        )
        self.assertEqual(
            float(np.abs(noise_of(np.stack([voice] * 2).astype(np.float32))[0]).max()),
            0.0,
        )

    def test_a_soft_note_held_in_a_pause_stays_in_the_voice(self) -> None:
        clean, noise = example()
        note = np.zeros(clean.shape[1], np.float32)
        note[int(6.2 * RATE) : int(7.2 * RATE)] = sung(1.0, 330) * 0.03
        taken = noise_of(clean + note + noise * 0.0002)[0]
        inside = slice(int(6.3 * RATE), int(7.1 * RATE))
        self.assertLess(
            (taken[:, inside] ** 2).mean(), 0.01 * (note[inside] ** 2).mean()
        )

    def test_notes_and_moments_keep_step_through_a_long_song(self) -> None:
        found = notes(
            slowed(
                np.concatenate(
                    (
                        np.zeros((2, 300 * RATE), np.float32),
                        np.stack([sung(1.0, 220)] * 2),
                    ),
                    1,
                )
            )
        )
        there = np.flatnonzero(~np.isnan(by_moments(found, 301 * 50)))
        self.assertGreaterEqual(there[0], 300 * 50 - 2)
        self.assertLessEqual(there[0], 300 * 50 + 4)

    def test_a_hum_far_below_the_note_is_taken_under_the_voice_too(self) -> None:
        clean, _ = example()
        at = np.arange(clean.shape[1]) / RATE
        low, high = (
            np.sin(2 * np.pi * hertz * at).astype(np.float32) * 0.001
            for hertz in (60, 300)
        )
        noise = noise_of(clean + low + high)[0]
        under = slice(int(4.4 * RATE), int(5.1 * RATE))
        self.assertLess(
            ((noise[:, under] - low[under]) ** 2).mean(), 0.1 * (low[under] ** 2).mean()
        )


if __name__ == "__main__":
    unittest.main()
