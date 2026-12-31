# ruff: noqa: PLR2004
from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_sources.clean.noise_laid import BAND, SOLO, VOICE, loud_power
from musetric_toolkit.stem_training import noise_lesson, opera_bands
from musetric_toolkit.stem_training.clean_sides import (
    SEAM_S,
    bands_from_tracks,
    cut_stems,
    end_to_end,
    heard_clean,
    left_between,
    little_left,
    together,
    told,
    told_by_moment,
    too_near,
    with_its_room,
    without_a_room,
)
from musetric_toolkit.stem_training.clean_songs import CLEANED, sha_of
from musetric_toolkit.stem_training.hearings import Card
from musetric_toolkit.stem_training.looked_at import look_at
from musetric_toolkit.stem_training.noise_lesson import (
    ALONE_STEP,
    LEARNING,
    MIX,
    OCTAVES,
    TESTING,
    LessonRecipe,
    NoiseLesson,
    Recordings,
    SteadyNoises,
    asked_while_it_sounds,
    by_people,
    ends_at,
    laid_anew,
    longest_s,
    noise_alone,
    quickly_at_rate,
    shares,
    true_up_to,
)
from musetric_toolkit.stem_training.noises import repeated
from musetric_toolkit.stem_training.opera_bands import hum_in, players_of, who_hums
from musetric_toolkit.stem_training.opera_now import laid_out, newest, with_new_takes
from musetric_toolkit.stem_training.own_noise import (
    BY_MOMENT,
    BY_RESTS,
    BY_THE_CUT,
    BY_THE_RULE,
    CELL,
    UNDER_THE_PLAYING,
    Own,
    cells_of,
    counted_octaves,
    fades_into,
    left_by_the_cut,
    noise_in_rests,
    octave_powers,
    own_noise,
    under_the_playing,
)
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.train_loudness import LoudnessPlan, LoudnessRun
from musetric_toolkit.stem_training.two_loudnesses import Truth, octave_of

setUpModule = use_catalog

CPU = torch.device("cpu")


def reviewed(row):
    return ""


def answered(sound: str, question: str = "horn-2.clean") -> dict:
    return {"sound": sound, "page": "round-1", "question": question, "answer": "clean"}


SMALL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "song_width": 16,
    "song_heads": 2,
    "song_depth": 1,
    "frames": 48,
}
QUIET = {
    "roomed": 0.0,
    "breathed": 0.0,
    "long_breaths": 0.0,
    "low_end": 0.0,
    "compressed": 0.0,
    "gated": 0.0,
    "toned": 0.0,
    "dull": 0.0,
    "mono": 0.0,
    "lows": 0.0,
}


def sung(seconds: int = 8, own: float = 0.0, seed: int = 1) -> np.ndarray:
    time, draw = (np.arange(seconds * RATE) / RATE, np.random.default_rng(seed))
    tone = (
        0.1
        * sum(np.sin(2 * np.pi * 220 * part * time) / part for part in range(1, 30))
        * (time % 2 < 1.2)
    )
    return tone + own * draw.standard_normal(len(time))


def tensor(wave: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(wave.astype(np.float32))[None]


def comes_back(wave: torch.Tensor) -> np.ndarray:
    mono, length = (wave.mean(0).double(), wave.shape[1])
    size = 2 ** int(np.ceil(np.log2(2 * length)))
    power = torch.fft.rfft(mono, size).abs().square()
    even = torch.nn.functional.avg_pool1d(
        power[None], 401, 1, 200, count_include_pad=False
    )[0]
    white, hertz = (
        (power / even.clamp(min=1e-30)).clamp(max=4.0),
        torch.arange(len(power)) * RATE / size,
    )
    white[(hertz < 300) | (hertz > 14000)] = 0
    alike = (
        torch.fft.irfft(white, size)[:length]
        / (white.sum() * 2 / size)
        * length
        / (length - torch.arange(length))
    )
    alike[: RATE // 4] = 0
    return alike[: length // 2].numpy()


class LaidAnew(unittest.TestCase):

    def setUp(self):
        draw, time = (np.random.default_rng(3), np.arange(3 * RATE) / RATE)
        self.hiss = tensor(0.01 * draw.standard_normal(3 * RATE))
        self.hum = tensor(
            0.01
            * sum(np.sin(2 * np.pi * 50 * part * time + part) for part in range(1, 80))
            + 0.001 * draw.standard_normal(3 * RATE)
        )

    def test_no_lag_of_a_short_noise_stands_out_and_a_ring_would_be_found(self):
        self.assertGreater(
            comes_back(repeated(self.hiss, 20 * RATE, np.random.default_rng(1))).max(),
            0.8,
        )
        for seed, seconds in ((1, 12), (2, 20), (3, 45)):
            laid = laid_anew(
                [self.hiss], seconds * RATE, np.random.default_rng(seed), True
            )
            self.assertEqual(laid.shape, (1, seconds * RATE))
            self.assertLess(comes_back(laid).max(), 0.2)

    def test_a_hum_comes_back_with_its_own_period_alone_and_keeps_its_lines(self):
        for seed in range(3):
            laid = laid_anew([self.hum], 20 * RATE, np.random.default_rng(seed), False)
            periods = np.flatnonzero(comes_back(laid) > 0.2) / RATE * 50
            self.assertLess(np.abs(periods - periods.round()).max(initial=0.0), 0.02)

            def power(wave):
                return (
                    torch.stft(
                        wave,
                        8820,
                        2205,
                        window=torch.hann_window(8820),
                        center=False,
                        return_complex=True,
                    )
                    .abs()
                    .square()
                    .mean((0, 2))
                )

            here, there = (power(laid), power(self.hum))
            lines = torch.arange(1, 80) * 10
            self.assertLess(
                float((10 * torch.log10(here[lines] / there[lines])).abs().max()), 2.0
            )

    def test_the_loudness_stays_even_over_the_joins(self):
        for wave, turning in ((self.hiss, True), (self.hum, False)):
            laid = laid_anew(
                [wave, 1.5 * wave[:, RATE:]],
                20 * RATE,
                np.random.default_rng(4),
                turning,
            )
            level = 10 * torch.log10(
                torch.nn.functional.avg_pool1d(laid.square(), RATE // 25, RATE // 25)
            )
            self.assertLess(float(level.max() - level.min()), 3.0)

    def test_a_noise_that_is_long_enough_is_laid_unbroken(self):
        laid = laid_anew([self.hiss], 2 * RATE, np.random.default_rng(5), True)
        self.assertTrue(
            any(
                torch.equal(laid[0], self.hiss[0, start : start + 2 * RATE])
                for start in (self.hiss[0] == laid[0, 0]).nonzero()[:, 0].tolist()
            )
        )


class Ends(unittest.TestCase):

    def test_a_wall_is_found_and_a_gentle_fall_is_none(self):
        spectrum, hertz = (
            np.fft.rfft(np.random.default_rng(6).standard_normal(8 * RATE)),
            np.fft.rfftfreq(8 * RATE, 1 / RATE),
        )
        gentle = spectrum * 10 ** (-hertz / 1000 * 6 / 20)
        self.assertIsNone(ends_at(tensor(np.fft.irfft(gentle))))
        for wall in (11000, 16000):
            found = ends_at(
                tensor(np.fft.irfft(gentle * np.where(hertz < wall, 1.0, 0.001)))
            )
            self.assertTrue(wall - 500 < found <= wall)


class OwnNoise(unittest.TestCase):

    def test_it_is_read_in_the_rests_and_close_to_the_truth(self):
        true = (
            10
            * torch.log10(
                octave_powers(tensor(sung(own=0.001) - sung())).mean(1)
            ).numpy()
        )
        found = np.array(own_noise(tensor(sung(own=0.001)), BY_RESTS).db)
        self.assertLess(np.abs(found - true)[2:].max(), 3.0)
        relative = np.array(
            noise_in_rests(tensor(sung(own=0.0001)), 0.02)
        ) + 10 * np.log10(0.02)
        self.assertLess(np.abs(relative + 20 - true)[3:].max(), 2.0)

    def test_behind_a_gate_the_singing_itself_is_the_bound(self):
        wave = sung(own=0.001)
        wave[np.arange(len(wave)) / RATE % 2 > 1.2] = 0
        true, its = (
            10
            * torch.log10(
                octave_powers(tensor(sung(own=0.001) - sung())).mean(1)
            ).numpy(),
            own_noise(tensor(wave)),
        )
        while_it_sounds = 10 * np.log10(
            its.by_moment.power[
                :, np.arange(its.by_moment.cells) * CELL / RATE % 2 < 1.0
            ]
        )
        self.assertGreater((while_it_sounds.min(1) - true).min(), -1.5)
        self.assertLess(its.db[8], -50.0)
        self.assertEqual(own_noise(tensor(wave), BY_RESTS).by_moment.known.all(), False)

    def test_a_synthesiser_has_no_noise_but_what_its_file_holds_in_the_rests(self):
        floor = 3e-06 * np.random.default_rng(3).standard_normal(len(sung()))
        wave = sung(own=0.001) * (np.arange(len(floor)) / RATE % 2 < 1.2) + floor
        true, its = (
            10 * torch.log10(octave_powers(tensor(floor)).mean(1)).numpy(),
            own_noise(tensor(wave), BY_THE_RULE),
        )
        self.assertLess(np.abs(np.array(its.db) - true)[3:].max(), 3.0)
        self.assertTrue(its.by_moment.known.all())
        self.assertEqual(np.ptp(its.by_moment.power, 1).max(), 0.0)
        with self.assertRaises(ValueError):
            own_noise(tensor(sung(own=0.001)), BY_THE_RULE)

    def test_under_music_that_never_rests_the_bound_lies_between_its_partials(self):
        time = np.arange(8 * RATE) / RATE
        note = 440 * 2 ** (
            np.array([0, 5, 9, 2, 7, 11, 4, 8])[(time * 2).astype(int) % 8] / 12
        )
        tones = 0.05 * sum(
            np.sin(2 * np.pi * part * np.cumsum(note) / RATE) for part in range(1, 5)
        )
        true = (
            10
            * torch.log10(
                octave_powers(
                    tensor(0.0001 * np.random.default_rng(7).standard_normal(len(time)))
                ).mean(1)
            ).numpy()
        )
        found = np.array(
            own_noise(
                tensor(
                    tones + 0.0001 * np.random.default_rng(7).standard_normal(len(time))
                ),
                UNDER_THE_PLAYING,
            ).db
        )
        self.assertGreater((found - true).min(), -3.5)
        by_octaves = 10 * torch.log10(octave_powers(tensor(tones)).mean(1)).numpy()
        self.assertGreater((by_octaves - found)[4:6].min(), 10.0)
        between = (
            10
            * np.log10(
                under_the_playing(
                    tensor(
                        tones
                        + 0.0001 * np.random.default_rng(7).standard_normal(len(time))
                    )
                ).numpy()
            )
            - true
        )
        self.assertGreater(between[2:].min(), -1.5)
        self.assertLess(between[6:].max(), 4.0)

    def test_the_bound_between_the_partials_holds_for_a_noise_that_leans(self):
        time, draw = (np.arange(8 * RATE) / RATE, np.random.default_rng(5))
        noise = (
            np.convolve(draw.standard_normal(len(time)), 0.97 ** np.arange(200), "same")
            * 0.0001
        )
        tones = 0.05 * sum(
            np.sin(2 * np.pi * 220 * part * time + 3 * np.sin(2 * np.pi * 5 * time))
            for part in range(1, 9)
        )
        true = octave_powers(tensor(noise)).mean(1).numpy()
        for wave in (noise, noise + tones):
            found = own_noise(tensor(wave)).by_moment.power
            self.assertGreater(
                float(10 * np.log10(np.quantile(found, 0.05, 1) / true).min()), -3.0
            )

    def test_an_octave_counts_ten_decibels_over_the_own_noise(self):
        noise = (
            torch.from_numpy(
                np.random.default_rng(2)
                .standard_normal((2, 6 * RATE))
                .astype(np.float32)
            )
            * 0.01
        )
        own = octave_powers(noise).mean(1).numpy()
        self.assertTrue(counted_octaves(noise, own / 10**1.4).all())
        self.assertFalse(counted_octaves(noise, own / 10**0.9).any())
        mixed = own / 10**1.4
        mixed[5] = own[5]
        self.assertEqual(np.flatnonzero(~counted_octaves(noise, mixed)).tolist(), [5])
        self.assertFalse(counted_octaves(torch.zeros(2, 6 * RATE), own * 0).any())

    def test_a_rest_cut_to_silence_says_nothing_about_the_noise_between_the_notes(self):
        time = np.arange(12 * RATE) / RATE
        hum = 0.001 * sum(np.sin(2 * np.pi * 60 * part * time) for part in (3, 5, 7, 9))
        dither = 1e-06 * np.random.default_rng(9).standard_normal(len(time))
        its = own_noise(
            tensor(np.where(time % 6 < 4, sung(12) + hum, 0) + dither), BY_RESTS
        )
        true = 10 * torch.log10(octave_powers(tensor(hum)).mean(1)).numpy()
        self.assertLess(np.abs(np.array(its.db) - true)[[2, 3, 4]].max(), 3.5)
        cells = its.by_moment.power[2]
        in_the_rest = its.by_moment.power[
            :, cells_of(int(4.5 * RATE)) : cells_of(int(5.5 * RATE))
        ].mean(1)
        off = np.abs(
            10 * np.log10(in_the_rest / octave_powers(tensor(dither)).mean(1).numpy())
        )
        self.assertLess(off[4:].max(), 1.0)
        self.assertLess(
            off[:4].max(),
            2.5,
            (
                "under 500 Hz a cell of 40 ms holds few independent "
                "values, and the loudest of its neighbours, which is "
                "what is told, lies up to 2 dB over their mean"
            ),
        )
        self.assertGreater(float(cells[: cells_of(4 * RATE)].min()), 0.0)

    def test_a_rest_of_true_zeros_holds_no_noise_at_all(self):
        time = np.arange(12 * RATE) / RATE
        for proof in (BY_RESTS, UNDER_THE_PLAYING, BY_MOMENT):
            its = own_noise(
                tensor(np.where(time % 6 < 4, sung(12, 0.001), 0)), proof
            ).by_moment
            inside = its.power[:, cells_of(int(4.5 * RATE)) : cells_of(int(5.5 * RATE))]
            self.assertTrue((inside == 0.0).all())
            self.assertTrue(
                its.known[
                    :, cells_of(int(4.5 * RATE)) : cells_of(int(5.5 * RATE))
                ].all()
            )

    def test_the_hiss_of_rounding_in_a_cut_rest_is_noise_of_its_own(self):
        time, draw = (np.arange(12 * RATE) / RATE, np.random.default_rng(11))
        rest = time % 6 > 4
        wave = (
            np.round(
                np.where(rest, 0, sung(12)) * 32767
                + draw.random(len(time))
                - draw.random(len(time))
            )
            / 32767
        )
        inside = slice(cells_of(int(4.5 * RATE)), cells_of(int(5.5 * RATE)))
        true = (
            octave_powers(tensor(wave[int(4.5 * RATE) : int(5.5 * RATE)]))
            .mean(1)
            .numpy()
        )
        for proof in (BY_RESTS, UNDER_THE_PLAYING, BY_MOMENT):
            its = own_noise(tensor(wave), proof).by_moment
            off = 10 * np.log10(its.power[4:, inside] / true[4:, None] + 1e-20)
            self.assertTrue(its.known[:, inside].all())
            self.assertGreater(float(off.min()), -2.0)
            self.assertLess(float(np.median(off, 1).max()), 3.0)
            louder = torch.from_numpy(
                draw.standard_normal((2, len(time))).astype(np.float32)
            ) * 10 ** (-101 / 20)
            self.assertFalse(counted_octaves(louder, its.power)[4:, inside].any())

    def test_a_note_that_dies_into_silence_says_nothing_about_the_noise(self):
        time, draw = (np.arange(24 * RATE) / RATE, np.random.default_rng(12))
        within, tones = (
            time % 8,
            0.05
            * sum(np.sin(2 * np.pi * 440 * part * time) / part for part in range(1, 5)),
        )
        fade = np.where(within < 4, 1.0, 10 ** (-(within - 4) * 20 / 20)) * (within < 7)
        piano = tensor((tones + 0.0001 * draw.standard_normal(len(time))) * fade)
        true = (
            10
            * torch.log10(
                octave_powers(tensor(0.0001 * draw.standard_normal(len(time)))).mean(1)
            ).numpy()
        )
        found = np.array(own_noise(piano, BY_RESTS).db)
        self.assertGreater((found - true)[2:].min(), -1.5)
        level = 10 * torch.log10(octave_powers(piano, CELL).sum(0) + 1e-20)
        fades = fades_into(level, level < -150)
        self.assertGreater(
            float(
                fades[cells_of(int(4.2 * RATE)) : cells_of(int(6.8 * RATE))]
                .float()
                .mean()
            ),
            0.99,
        )
        self.assertFalse(bool(fades[: cells_of(int(2.5 * RATE))].any()))

    def test_a_room_that_stands_still_before_a_cut_is_no_fade(self):
        level = torch.tensor(
            [-20.0] * 50 + [-70.0, -69.0, -71.0] * 20 + [-140.0] * 30 + [-20.0] * 50
        )
        self.assertEqual(fades_into(level, level < -115).nonzero().tolist(), [])

    def test_the_rounding_of_a_file_is_the_limit_only_where_its_floor_is_seen_there(
        self,
    ):
        time, draw = (np.arange(8 * RATE) / RATE, np.random.default_rng(13))
        chord = (
            0.03
            * sum(
                np.sin(2 * np.pi * hertz * time) for hertz in np.arange(200, 3000, 12.0)
            )
            / 10
        )
        rounded = tensor(np.round(chord * 32768) / 32768)
        before, after = (
            np.array(own_noise(rounded, UNDER_THE_PLAYING, at_its_rounding=at).db)
            for at in (False, True)
        )
        self.assertGreater((before - after)[5:7].min(), 10)
        self.assertEqual(np.delete(before - after, [5, 6]).tolist(), [0.0] * 8)
        self.assertLess(np.abs(after[5:7] - np.array([-108.4, -105.4])).max(), 0.3)
        with self.assertRaisesRegex(ValueError, "over the rounding"):
            own_noise(
                rounded + tensor(0.0003 * draw.standard_normal(len(time))),
                UNDER_THE_PLAYING,
                at_its_rounding=True,
            )

    def test_a_low_room_that_was_never_cut_is_still_read_in_its_rests(self):
        its = own_noise(tensor(sung(own=3e-05)), BY_RESTS)
        self.assertTrue((its.by_moment.power > 0).all())
        true = (
            10
            * torch.log10(
                octave_powers(tensor(sung(own=3e-05) - sung())).mean(1)
            ).numpy()
        )
        self.assertLess(np.abs(np.array(its.db) - true)[2:].max(), 3.0)

    def test_the_own_noise_moves_with_the_pitch(self):
        power, known = (np.zeros((OCTAVES, 3)), np.ones((OCTAVES, 3), bool))
        power[4], known[4] = (1.0, False)
        for semitones, where in ((12, 5), (-12, 3)):
            moved = Own(power, known).higher(semitones)
            self.assertEqual(
                (moved.power.argmax(0).tolist(), (~moved.known).argmax(0).tolist()),
                ([where] * 3, [where] * 3),
            )
            self.assertEqual(int((~moved.known).sum()), 3)
        half = Own(power, known).higher(6)
        self.assertEqual((~half.known[:, 0]).nonzero()[0].tolist(), [4, 5])

    def test_what_the_cut_leaves_is_read_from_what_it_took(self):
        draw = np.random.default_rng(3)
        times, sings = (
            np.arange(24 * RATE) / RATE,
            np.arange(24 * RATE) // (4 * RATE) % 2 == 0,
        )
        voice = (
            sum(0.1 * np.sin(2 * np.pi * 220 * part * times) for part in range(1, 30))
            * sings
        )
        noise = np.where(times < 14, 1.0, 3.0) * draw.normal(0, 0.001, len(times))
        recording = torch.from_numpy((voice + noise).astype(np.float32))[None]
        cleaned = torch.from_numpy((voice + 0.7 * noise * sings).astype(np.float32))[
            None
        ]
        own = left_by_the_cut(recording, cleaned)
        self.assertEqual(own.cells, cells_of(len(times)))
        true = octave_powers(torch.from_numpy(noise.astype(np.float32))[None])
        for first, last in ((1, 3), (9, 11), (17, 19)):
            at = slice(round(first * RATE / CELL), round(last * RATE / CELL))
            there = 10 * np.log10(
                true[4:9, round(first * RATE / 2048) : round(last * RATE / 2048)]
                .mean(1)
                .numpy()
            )
            told_db = 10 * np.log10(np.median(own.power[4:9, at], 1))
            self.assertLess(float(np.abs(told_db - there + 4).max()), 6)
        resting = slice(round(5.5 * RATE / CELL), round(7 * RATE / CELL))
        self.assertLess(float(own.power[4:9, resting].max()), 1e-12)
        nearer = left_by_the_cut(recording, cleaned, [-40.0] * OCTAVES)
        self.assertGreater(
            float(np.median(nearer.power[4:9, : round(3 * RATE / CELL)])), 1e-05
        )

    def test_the_share_that_is_asked_is_told_while_it_sounds(self):
        clean = torch.zeros(2, 40 * CELL)
        clean[:, : 10 * CELL] = 0.1
        counted = np.zeros((OCTAVES, 40), bool)
        counted[:, 10:] = True
        self.assertEqual(asked_while_it_sounds(counted, clean), 0)
        counted[3:5, :5] = True
        self.assertAlmostEqual(asked_while_it_sounds(counted, clean), 2 / 5 / 2, 2)
        self.assertIsNone(asked_while_it_sounds(counted, clean * 0))

    def test_the_own_noise_goes_where_its_moment_goes(self):
        power = np.zeros((OCTAVES, 50))
        power[4, 20] = 1.0
        own = Own(power, np.ones(power.shape, bool))

        def here(moved):
            return np.flatnonzero(moved.power[4]).tolist()

        self.assertEqual(here(own.heard_at(np.arange(30) * CELL + 10 * CELL)), [10])
        self.assertEqual(
            here(own.heard_at(np.arange(30) * CELL + 10 * CELL + 100)), [9, 10]
        )
        self.assertEqual(here(own.heard_at(np.arange(100) * CELL - 40 * CELL)), [60])
        self.assertEqual(
            here(own.heard_at(np.arange(40) * CELL * 1.12, 1.12)), [17, 18]
        )
        self.assertEqual(here(own.echoed()), list(range(20, 33)))
        self.assertEqual(here(Own.nothing(80).beside(own, 25)), [45])

    def test_closing_up_takes_the_own_noise_along(self):
        time, draw = (np.arange(8 * RATE) / RATE, np.random.default_rng(1))
        loud = np.where(time % 2 < 1.0, 0.1, 0.0) * draw.standard_normal(len(time))
        loud += np.where((time > 4.2) & (time < 4.8), 0.3, 0.0) * np.sin(
            2 * np.pi * 300 * time
        )
        power = np.zeros((OCTAVES, cells_of(len(time))))
        power[3, cells_of(int(4.2 * RATE)) : cells_of(int(4.8 * RATE)) - 1] = 1.0
        lesson = SimpleNamespace(recipe=LessonRecipe(), device=CPU)
        closed, own = NoiseLesson.closed_up(
            lesson,
            tensor(loud).expand(2, -1),
            Own(power, np.ones(power.shape, bool)),
            draw,
        )
        tone = octave_powers(closed, CELL)[3]
        marked = own.power[3][: len(tone)] > 0
        self.assertGreater(int(marked.sum()), 20)
        self.assertGreater(
            float(tone[marked].median()), 30 * float(tone[~marked].median())
        )


class Reading(unittest.TestCase):

    def test_another_rate_is_read_in_time_and_at_its_loudness(self):
        for rate in (48000, 96000, 22050, 16000):
            wave = np.sin(2 * np.pi * 440 * np.arange(rate * 2 + 7) / rate)[None]
            read = quickly_at_rate(wave, rate)
            self.assertEqual(read.shape[1], round(wave.shape[1] * RATE / rate))
            inner = slice(RATE // 4, RATE)
            self.assertLess(
                np.abs(
                    read[0] - np.sin(2 * np.pi * 440 * np.arange(read.shape[1]) / RATE)
                )[inner].max(),
                0.001,
            )


class NotKnown(unittest.TestCase):

    def setUp(self):
        time = np.arange(8 * RATE) / RATE
        held = 0.05 * sum(np.sin(2 * np.pi * 440 * part * time) for part in range(1, 5))
        self.held = held + 1e-06 * np.random.default_rng(8).standard_normal(len(time))

    def test_music_that_never_rests_tells_a_bound_and_no_noise(self):
        for proof in (UNDER_THE_PLAYING, BY_RESTS):
            its = own_noise(tensor(self.held), proof)
            self.assertEqual(
                (~its.by_moment.known).all(1).nonzero()[0].tolist(), [3, 4, 5]
            )
        for own, known in ((0.001, True), (3e-05, True), (3e-06, False)):
            self.assertEqual(
                bool(own_noise(tensor(sung(own=own)), BY_RESTS).by_moment.known.all()),
                known,
            )

    def test_a_compressed_recording_with_rests_is_told_by_them_and_listed(self):
        wave = sung(own=0.001)
        sounds = np.arange(len(wave)) / RATE % 2 < 1.2
        its = own_noise(
            tensor(np.where(sounds, sung() + 0.1 * (wave - sung()), wave)), BY_RESTS
        )
        self.assertEqual([octave for octave, _, _ in its.doubts], [0, 1, 8, 9])
        self.assertGreater(
            min((rests - under for octave, rests, under in its.doubts if octave > 7)),
            15.0,
        )
        self.assertLess(
            np.abs(np.array(its.db) - np.array(own_noise(tensor(wave), BY_RESTS).db))[
                6:
            ].max(),
            2.0,
        )

    def test_an_octave_that_is_not_known_leaves_the_cost_unless_a_noise_stands_over_the_bound(  # noqa: E501
        self,
    ):
        with tempfile.TemporaryDirectory() as held:
            path, its = (
                Path(held) / "a.wav",
                own_noise(tensor(self.held), UNDER_THE_PLAYING),
            )
            sf.write(path, self.held, RATE, subtype="FLOAT")
            row = {
                "kind": SOLO,
                "song": "a",
                "track": "t",
                "file": str(path),
                "why": "made",
                "accepted": "a test",
                **told_by_moment(its.by_moment, Path(held) / "a.npz"),
            }
            noises = SteadyNoises(
                [
                    {
                        **row,
                        "noise": "hiss",
                        "person": "b",
                        "kind": "hiss",
                        "half": LEARNING,
                        "from": 0,
                        "to": 8,
                    }
                ]
            )
            recipe = LessonRecipe(
                **QUIET, seconds=(4.0, 5.0), without_rests=0.0, varispeed=0.0, noise=0.0
            )
            made = NoiseLesson(
                Recordings([row], not_heard=reviewed), noises, recipe, CPU
            ).draw(np.random.default_rng(1))
        self.assertEqual(made.limit.isinf().all(1).nonzero()[:, 0].tolist(), [3, 4, 5])
        self.assertEqual(
            made.limit.isinf().any(1).tolist(), made.limit.isinf().all(1).tolist()
        )

        def truth(counted, limit):
            return Truth(
                made.noise[None], counted[None], limit[None], torch.tensor([2.0 * RATE])
            ).for_bins(4096)

        weight, octave = (
            truth(made.counted, made.limit)[2][0, :, 0],
            octave_of(torch.arange(2049) * RATE / 4096),
        )
        self.assertEqual(sorted(set(octave[weight == 0].tolist())), [3, 4, 5])
        self.assertTrue(
            all(part.isfinite().all() for part in truth(made.counted, made.limit))
        )


class Lists(unittest.TestCase):

    def test_the_newest_take_of_a_player_stands_in_for_the_older_one(self):
        with tempfile.TemporaryDirectory() as folder:
            older, newer = (Path(folder) / "older", Path(folder) / "newer")
            for home, names in (
                (older, ("horn.wav", "oboe.wav")),
                (newer, ("horn.wav",)),
            ):
                home.mkdir()
                for name in names:
                    (home / name).write_text(home.name)
            (newer / "horn.json").write_text("its microphone")
            laid_out(newest([older, newer]), Path(folder) / "now")
            self.assertEqual(
                [
                    (path.name, path.read_text())
                    for path in sorted((Path(folder) / "now").iterdir())
                ],
                [
                    ("horn.json", "its microphone"),
                    ("horn.wav", "newer"),
                    ("oboe.wav", "older"),
                ],
            )
        rows = [
            {"song": "horn", "track": "1", "file": "old"},
            {"song": "piano", "track": "1", "file": "kept"},
        ]
        self.assertEqual(
            [
                row["file"]
                for row in with_new_takes(
                    rows, [{"song": "horn", "track": "1", "file": "new"}]
                )
            ],
            ["new", "kept"],
        )
        with self.assertRaises(SystemExit):
            with_new_takes(rows, [{"song": "flute", "track": "1", "file": "new"}])

    def test_the_hum_of_a_player_is_heard_beside_the_music_and_a_note_is_none(self):
        rate, draw = (8000, np.random.default_rng(3))
        time = np.arange(40 * rate) / rate
        room, note = (
            0.0001 * draw.standard_normal(len(time)),
            0.1 * np.sin(2 * np.pi * 446 * time) * (time % 10 < 6),
        )
        hum = 0.001 * np.sin(2 * np.pi * 450 * time)
        self.assertAlmostEqual(
            hum_in(room + note + hum, rate) / hum_in(room + hum, rate), 1.0, delta=0.05
        )
        self.assertLess(hum_in(room + note, rate), 0.01 * hum_in(room + hum, rate))
        self.assertEqual(hum_in(0 * room, rate), 0.0)

    def test_only_players_who_carry_the_hum_are_chosen(self):
        self.assertEqual(
            who_hums({"quiet": 0.001, "loud": 1.0, "silent": 0.0, "middle": 0.5}),
            ["loud", "middle"],
        )
        self.assertEqual(who_hums({"silent": 0.0, "too": 0.0}), [])

    def test_players_of_an_opera_are_laid_together_from_the_beginning(self):
        recipe = {
            "clips": [
                {
                    "id": "x",
                    "tracks": [
                        {"name": "baritone", "sources": [1]},
                        {"name": "instrumental", "sources": [2, 3]},
                    ],
                }
            ]
        }
        self.assertEqual(players_of(recipe, "x"), [2, 3])
        self.assertEqual(
            opera_bands.together(np.ones(2), np.ones(4)).tolist(), [2, 2, 1, 1]
        )

    def test_no_person_and_no_noise_has_more_than_its_share(self):
        people = {
            **{f"judy {at}": "judy" for at in range(30)},
            **{f"{at}": f"person {at}" for at in range(60)},
        }
        found = shares(people)
        self.assertAlmostEqual(sum(found.values()), 1.0)
        self.assertLessEqual(max(found.values()), 1 / 50)
        self.assertLessEqual(
            sum((found[name] for name, person in people.items() if person == "judy")),
            1 / 10,
        )

    def test_with_few_people_one_still_has_no_more_than_five_noises_of_others(self):
        found = shares(
            {**{f"judy {at}": "judy" for at in range(23)}, "b": "b", "c": "c"}
        )
        self.assertAlmostEqual(
            sum(found[f"judy {at}"] for at in range(23)) / found["b"], 5.0
        )

    def test_a_noise_counts_up_to_the_first_area_a_coder_emptied(self):
        self.assertEqual(true_up_to({"top_hz": None}), RATE)
        self.assertEqual(
            true_up_to({"top_hz": 15996, "holes": [1.0, 1.4, 7.6, 8.2, 1.1]}), 8000
        )
        self.assertEqual(
            true_up_to({"top_hz": 9905, "holes": [1.0, 1.0, 1.0, 1.0, 9.0]}), 9905
        )

    def test_nothing_is_learned_from_without_the_word_of_the_owner(self):
        with tempfile.TemporaryDirectory() as held:
            path = Path(held) / "a.wav"
            sf.write(path, sung(2), RATE, subtype="FLOAT")
            row = {
                "kind": VOICE,
                "song": "a",
                "track": "lead",
                "file": str(path),
                "why": "alone in a room",
                "own_noise_db": [-90] * OCTAVES,
            }
            for wrong in (
                {**row, "why": ""},
                {**row, "own_noise_db": None},
                {**row, "kind": "guess"},
            ):
                with self.assertRaises(SystemExit):
                    Recordings([wrong], not_heard=reviewed)
            self.assertEqual(
                len(Recordings([{**row, "headphones": ""}], not_heard=reviewed).waves),
                1,
            )
            for wrong in (
                row,
                {**row, "accepted": "called clean by the owner by ear"},
                {**row, "heard": [answered("the file before the hum was taken out")]},
                {**row, "made_from": ["a"], "heard": [answered("a")]},
            ):
                with self.assertRaisesRegex(SystemExit, "waits for the ear"):
                    Recordings([wrong])

    def test_what_waits_for_a_word_is_left_out_and_named(self):
        with tempfile.TemporaryDirectory() as held:
            folder, rows, answers = (Path(held), [], {})
            meta = {
                "items": [
                    {
                        "id": "x",
                        "questions": [
                            {
                                "id": name,
                                "text": "Is the recording clean?",
                                "parts": [
                                    {
                                        "kind": "choice",
                                        "options": ["clean", "a hum below"],
                                    }
                                ],
                            }
                            for name in (
                                "singer.clean",
                                "horn-2.clean",
                                "CORO_01.clean",
                            )
                        ],
                    }
                ]
            }
            (folder / "round-1").mkdir()
            (folder / "round-1" / "listen-meta.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
            (folder / "round-1" / "answers.json").write_text(
                json.dumps(
                    {
                        "answers": {
                            "singer.clean.0": "clean",
                            "horn-2.clean.0": "clean",
                            "CORO_01.clean.0": "a hum below",
                        }
                    }
                ),
                encoding="utf-8",
            )
            for at, name in enumerate(
                ("reader", "singer", "Donizetti_HR_2", "Verdi_HO4")
            ):
                sf.write(
                    folder / f"{name}.wav",
                    np.full(100, at / 100),
                    RATE,
                    subtype="FLOAT",
                )

            def sound(name):
                return sha_of(folder / f"{name}.wav")

            row = {
                "kind": SOLO,
                "track": "01",
                "half": LEARNING,
                "file": str(folder / "reader.wav"),
                "why": "alone",
            }
            rows = [
                {
                    **row,
                    "song": "reader",
                    "seen_under": "dark, and called clean by the owner by ear",
                },
                {**row, "song": "singer", "file": str(folder / "singer.wav")},
            ]
            rows += [
                {**row, "song": "Donizetti horn", "track": "HR_2"},
                {**row, "song": "Verdi horn", "track": "HO4"},
            ]
            answers = {
                word["sound"]: word
                for word in (
                    answered(sound("singer"), "singer.clean"),
                    answered(sound("Donizetti_HR_2"), "CORO_01.clean"),
                    answered(sound("Verdi_HO4")),
                )
            }
            refused, _ = heard_clean(
                [{**rows[3], "half": TESTING}, rows[3]], answers, {}, folder
            )
            with (
                mock.patch("musetric_toolkit.stem_training.review.ROUNDS", folder),
                mock.patch("musetric_toolkit.stem_training.review.DATA", folder),
                mock.patch(
                    "musetric_toolkit.stem_training.clean_sides.never_clean",
                    return_value="",
                ),
            ):
                kept, waiting = heard_clean(
                    rows, answers, {"singer": "a band plays on"}, folder
                )
                but_one, out = heard_clean(
                    rows,
                    answers,
                    {},
                    folder,
                    not_whole={"singer 01": "it ticks later on"},
                )
        self.assertEqual(
            [(row["song"], row["half"], row["recordings"]) for row in refused],
            [("Verdi horn", TESTING, [""])],
        )
        self.assertEqual([row["song"] for row in kept], ["singer", "Verdi horn"])
        self.assertEqual(kept[0]["proof"], UNDER_THE_PLAYING)
        self.assertEqual(kept[1]["made_from"], [kept[1]["heard"][0]["sound"]])
        self.assertEqual(
            [row.get("headphones") for row in kept],
            ["headphones under the singing: a band plays on", None],
        )
        self.assertEqual(
            [line.partition(":")[0] for line in waiting],
            ["solo reader 01", "solo Donizetti horn HR_2"],
        )
        self.assertIn("a hum below", waiting[1])
        self.assertEqual([row["song"] for row in but_one], ["Verdi horn"])
        self.assertIn(
            (
                "solo singer 01: clean in the passage he heard, not "
                "as a whole: it ticks later on"
            ),
            out,
        )

    def test_a_voice_teaches_only_when_nothing_played_along(self):
        with tempfile.TemporaryDirectory() as held:
            path = Path(held) / "a.wav"
            sf.write(path, sung(2), RATE, subtype="FLOAT")
            row = {
                "kind": VOICE,
                "song": "a",
                "track": "lead",
                "file": str(path),
                "why": "alone in a room",
                "own_noise_db": [-90] * OCTAVES,
            }
            for wrong in (row, {**row, "headphones": "headphones: not known"}):
                with self.assertRaisesRegex(SystemExit, "does not teach"):
                    Recordings([wrong], not_heard=reviewed)
                self.assertEqual(
                    len(
                        Recordings(
                            [{**wrong, "half": TESTING}], not_heard=reviewed
                        ).waves
                    ),
                    1,
                )
            self.assertEqual(
                len(Recordings([{**row, "headphones": ""}], not_heard=reviewed).waves),
                1,
            )

    def test_a_voice_waits_for_its_word_and_for_the_answer_behind_it(self):
        voice = {"name": "a", "stem": "dry_lead", "half": "learn"}
        with tempfile.TemporaryDirectory() as held:
            cut = Path(held) / "d" / "dry_lead" / CLEANED
            cut.parent.mkdir(parents=True)
            cut.write_bytes(b"sound")
            words = {
                ("b", "dry_lead"): {"noise": "not known"},
                ("d", "dry_lead"): {
                    "noise": "clean",
                    "file": sha_of(cut),
                    "by": "another",
                    "at": "today",
                },
            }
            kept, waiting = cut_stems(
                [
                    voice,
                    {**voice, "name": "b"},
                    {**voice, "name": "c", "half": ""},
                    {**voice, "name": "d"},
                ],
                words,
                Path(held),
                {},
            )
        self.assertEqual(kept, [])
        self.assertEqual(
            [line.split(": ")[1] for line in waiting],
            [
                "no word",
                "not known",
                "on neither side",
                "no page, no question and no answer is named",
            ],
        )

    def test_a_voice_nobody_was_asked_about_goes_by_the_version_of_its_cut(self):
        voice, word = (
            {"name": "d", "stem": "dry_lead", "half": "learn", "set": "ours"},
            {
                "noise": "not asked",
                "headphones": "clean",
                "stem": "dry_lead",
                "at": "today",
                "out": [[4, 9]],
            },
        )
        with tempfile.TemporaryDirectory() as held:
            cut = Path(held) / "d" / "dry_lead" / CLEANED
            cut.parent.mkdir(parents=True)
            sf.write(cut, np.zeros((20 * RATE, 1)), RATE, subtype="PCM_24")

            def told_there(**known):
                return cut.with_name("cut.json").write_text(
                    json.dumps({"commit": "aaa", "told": {"seconds": 20.0, **known}}),
                    encoding="utf-8",
                )

            told_there(floor_known_s=20)
            of_the_file = {("d", "dry_lead"): {**word, "file": sha_of(cut)}}
            self.assertEqual(
                [
                    bool(too_near(row))
                    for row in (
                        {},
                        {"proof": BY_THE_CUT, "left_under_db": 29.9},
                        {"proof": BY_THE_CUT, "left_under_db": 30.0},
                        {"proof": BY_THE_CUT, "left_under_db": 20.0, "heard": [1]},
                    )
                ],
                [False, True, False, False],
            )
            unread = {
                "song": "a",
                "track": "dry_lead",
                "half": LEARNING,
                "proof": BY_THE_CUT,
            }
            self.assertEqual(
                without_a_room(
                    [
                        unread,
                        {**unread, "song": "b", "room_db": []},
                        {**unread, "song": "c", "half": TESTING},
                        {**unread, "song": "d", "proof": ""},
                    ]
                ),
                ["a dry_lead"],
            )
            room = with_its_room(
                {"song": "d", "track": "dry_lead"},
                {
                    ("d", "dry_lead"): {
                        "room_db": {
                            "500": -70.0,
                            "1000": -71.0,
                            "2000": -72.0,
                            "4000": -73.0,
                            "1000-8000": -66.0,
                        },
                        "under_db": {
                            "500": 20.0,
                            "1000": 45.0,
                            "2000": 41.0,
                            "4000": 48.0,
                            "1000-8000": 46.0,
                        },
                    }
                },
            )
            self.assertEqual(
                (room["room_db"], room["left_under_db"]),
                ([-200.0] * 4 + [-70.0, -71.0, -72.0, -73.0] + [-200.0] * 2, 41.0),
            )
            self.assertIn(
                "not asked",
                cut_stems(
                    [voice], {("d", "dry_lead"): {**word, "file": None}}, Path(held), {}
                )[1][0],
            )
            with mock.patch(
                "musetric_toolkit.stem_training.review.fault_of_cut",
                return_value="a version that is not accepted",
            ):
                self.assertIn(
                    "a version that is not accepted",
                    cut_stems([voice], of_the_file, Path(held), {})[1][0],
                )
            with mock.patch(
                "musetric_toolkit.stem_training.review.fault_of_cut", return_value=""
            ) as asked:
                (kept,), waiting = cut_stems([voice], of_the_file, Path(held), {})
                told_there(floor_known_s=12, floor_not_known_s=[[12, 20]])
                self.assertEqual(
                    cut_stems([voice], of_the_file, Path(held), {})[0][0]["out"],
                    [[4, 9], [12, 20]],
                )
                with mock.patch(
                    "musetric_toolkit.stem_training.held_seconds.listed",
                    return_value=[
                        {
                            "voice": "d.dry_lead",
                            "from": 13,
                            "to": 14.5,
                            "reason": "a hole",
                        }
                    ],
                ):
                    self.assertEqual(
                        cut_stems([voice], of_the_file, Path(held), {})[0][0]["out"],
                        [[4, 9], [13, 14.5], [12, 20]],
                    )
                    with (
                        mock.patch(
                            "musetric_toolkit.stem_training.held_seconds.share_held",
                            return_value=0.26,
                        ),
                        mock.patch(
                            "musetric_toolkit.stem_training.held_seconds"
                            ".over_the_quarter",
                            return_value={"d.dry_lead": "goes"},
                        ),
                    ):
                        self.assertIn(
                            "26% of its singing is held",
                            cut_stems([voice], of_the_file, Path(held), {})[1][0],
                        )
                told_there(floor_known_s=20, made_silent_s=[[14.1, 16.5]])
                self.assertEqual(
                    cut_stems([voice], of_the_file, Path(held), {})[0][0]["out"],
                    [[4, 9], [14.1, 16.5]],
                )
                for unknown in ({"floor_known_s": 0}, {"floor_known_s": 12}):
                    told_there(**unknown)
                    self.assertIn(
                        "knew no noise in it",
                        cut_stems([voice], of_the_file, Path(held), {})[1][0],
                    )
        self.assertEqual(
            (waiting, kept["cut_by"], kept["out"], asked.call_args.args[:2]),
            ([], "aaa", [[4, 9]], ("aaa", kept["sha256"])),
        )

    def test_a_look_names_the_file_and_the_version_that_cut_it(self):
        with tempfile.TemporaryDirectory() as held:
            cut = Path(held) / "d" / "dry_lead" / CLEANED
            cut.parent.mkdir(parents=True)
            cut.write_bytes(b"sound")
            with self.assertRaises(SystemExit):
                look_at(cut, "critic", "good", "today")
            cut.with_name("cut.json").write_text(
                json.dumps({"commit": "aaa"}), encoding="utf-8"
            )
            self.assertEqual(
                look_at(cut, "critic", "good", "today"),
                {
                    "by": "critic",
                    "song": "d",
                    "stem": "dry_lead",
                    "sound": sha_of(cut),
                    "commit": "aaa",
                    "verdict": "good",
                    "at": "today",
                },
            )

    def test_the_seconds_near_the_headphones_are_cut_out_of_a_voice(self):
        self.assertEqual(
            left_between([[2.4, 5.1], [9.0, 10.0]], 13.7), [(0, 2), (6, 9), (10, 13)]
        )
        self.assertEqual(
            left_between([[0.0, 1.0], [1.5, 2.5], [4.0, 5.0]], 7.0), [(3, 4), (5, 7)]
        )
        with (
            tempfile.TemporaryDirectory() as held,
            mock.patch("musetric_toolkit.stem_training.clean_sides.MADE", Path(held)),
        ):
            wave, folder = (sung(16, 0.0001), Path(held))
            for name in ("raw", "cleaned"):
                sf.write(folder / f"{name}.wav", wave, RATE, subtype="FLOAT")
            row = {
                "kind": VOICE,
                "song": "a",
                "track": "lead",
                "file": str(folder / "cleaned.wav"),
                "own_from": str(folder / "raw.wav"),
                "sha256": "the cut",
                "out": [[5.0, 8.0]],
            }
            made = told(row, folder / "own")
            heard_there, _ = sf.read(made["file"], always_2d=True)
            seam = round(SEAM_S * RATE)
            self.assertEqual(
                (made["seconds"], made["pieces"], made["made_from"]),
                (13.0, 2, ["the cut"]),
            )
            self.assertLess(
                np.abs(
                    heard_there[6 * RATE - seam : 7 * RATE - seam, 0]
                    - wave[9 * RATE : 10 * RATE]
                ).max(),
                1e-05,
            )
            self.assertEqual(
                Own.read(Path(made["own_by_moment"])).cells, cells_of(13 * RATE - seam)
            )

    def test_pieces_meet_without_a_hole_between_them(self):
        seam = round(SEAM_S * RATE)
        noise = torch.from_numpy(
            np.random.default_rng(1).normal(0, 0.1, (1, 6 * RATE)).astype(np.float32)
        )
        whole, taken_from = end_to_end(
            noise, [(0, RATE), (2 * RATE, 3 * RATE), (4 * RATE, 6 * RATE)]
        )
        self.assertEqual((whole.shape[1], len(taken_from)), (4 * RATE - 2 * seam,) * 2)
        self.assertLess(
            abs(float(whole[:, RATE - seam : RATE].square().mean().sqrt()) / 0.1 - 1),
            0.1,
        )
        self.assertEqual(
            [
                int(taken_from[at])
                for at in (0, RATE - seam - 1, RATE - seam, 2 * RATE - 2 * seam, -1)
            ],
            [0, RATE - seam - 1, 2 * RATE, 4 * RATE, 6 * RATE - 1],
        )
        inside = slice(2 * RATE, 3 * RATE)
        self.assertTrue(torch.equal(whole[:, inside], noise[:, taken_from[inside]]))

    def test_a_voice_of_which_a_moment_is_left_does_not_teach(self):
        row = {"half": LEARNING, "out": [[0, 60]], "once_s": 4.9}
        self.assertEqual(
            [
                little_left(row),
                little_left({**row, "once_s": 5.0}),
                little_left({**row, "half": TESTING}),
                little_left({**row, "out": None}),
            ],
            [True, False, False, False],
        )


class Sides(unittest.TestCase):

    def setUp(self):
        self.rows = [
            {"song": "one", "person": "a", "half": LEARNING},
            {"song": "two", "person": "b", "half": TESTING},
        ]

    def test_each_half_gets_its_people(self):
        self.assertEqual(by_people(self.rows, LEARNING), self.rows[:1])
        self.assertEqual(by_people(self.rows, TESTING), self.rows[1:])

    def test_nobody_stands_on_both_sides(self):
        tested = {"noise": "three", "person": "a", "half": TESTING}
        for rows, beside in (([*self.rows, tested], []), (self.rows, [tested])):
            with self.assertRaisesRegex(SystemExit, "both sides: a$"):
                by_people(rows, LEARNING, beside)

    def test_a_row_without_a_person_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "who made four"):
            by_people([*self.rows, {"song": "four", "half": LEARNING}], LEARNING)

    def test_a_song_only_listened_to_is_in_neither_half(self):
        told = {**noise_lesson.policy()}
        told["listened to, never learned from or tested with"] = ["one"]
        with mock.patch.object(noise_lesson, "policy", return_value=told):
            self.assertEqual(by_people(self.rows, LEARNING), [])
            self.assertEqual(by_people(self.rows, TESTING), self.rows[1:])


class Bands(unittest.TestCase):

    def setUp(self):
        self.held = tempfile.TemporaryDirectory()
        self.folder = Path(self.held.name)
        for name, wave in (("a", sung(4, 1e-05)), ("b", 0.5 * sung(6, 0.0001, 2))):
            sf.write(self.folder / f"{name}.wav", wave, RATE, subtype="FLOAT")
        self.shas = [sha_of(self.folder / f"{name}.wav") for name in "ab"]
        self.band = {
            "song": "x",
            "person": "y",
            "why": "z",
            "tracks": [
                {
                    "name": name,
                    "file": str(self.folder / f"{name}.wav"),
                    "sha256": sha,
                    "gain_db": gain,
                }
                for name, sha, gain in zip("ab", self.shas, (0.0, -6.0), strict=False)
            ],
        }

    def tearDown(self):
        self.held.cleanup()

    def made(
        self, answers: dict | None = None, by_measure: bool = False
    ) -> tuple[list[dict], list[str]]:
        return bands_from_tracks(
            [self.band], answers or {}, by_measure, self.folder / "made"
        )

    def test_the_tracks_of_a_song_are_added_at_their_loudness_and_their_noises_too(
        self,
    ):
        (row,), _ = self.made(by_measure=True)
        whole = sf.read(row["file"])[0][:, 0]
        parts = np.pad(sung(4, 1e-05), (0, 2 * RATE)) + 10 ** (-6 / 20) * 0.5 * sung(
            6, 0.0001, 2
        )
        gain = np.abs(whole).max() / np.abs(parts).max()
        self.assertLess(np.abs(whole - parts * gain).max(), 1e-05)
        self.assertAlmostEqual(
            row["own_noise_db"][9],
            10 * np.log10((2.5e-09 * 10 ** (-0.6) + 1e-10) * gain**2 * 0.27),
            delta=5.0,
        )

    def test_what_a_band_surely_hides_does_not_hang_on_how_loud_it_is_written(self):
        known = []
        for at, louder in enumerate((30.0, 20.0)):
            for track in self.band["tracks"]:
                track["gain_db"] = louder
            its = together(self.band, self.folder / f"by {at}")[1]
            known.append((its.known, np.round(10 * np.log10(its.power + 1e-20), 1)))
        np.testing.assert_array_equal(known[0][0], known[1][0])
        self.assertLess(np.abs(known[0][1] - known[1][1]).max(), 0.2)

    def test_of_a_song_with_parts_nobody_can_judge_only_the_others_are_taken(self):
        self.band["only"] = [[0, 1.5], [4, 5]]
        (row,), _ = self.made(by_measure=True)
        self.assertEqual(sf.info(row["file"]).frames, 2.5 * RATE)

    def test_nothing_that_is_clean_by_measure_alone_gets_into_a_run(self):
        self.assertEqual(
            self.made(),
            ([], ["band x from 2 tracks: no page, no question and no answer is named"]),
        )
        (row,), _ = self.made(by_measure=True)
        with self.assertRaises(SystemExit):
            Recordings([row])
        self.assertEqual(len(Recordings([row], trying=True).waves), 1)

    def test_an_answer_on_each_of_its_tracks_lets_a_band_in(self):
        with mock.patch(
            "musetric_toolkit.stem_training.review.fault_of_one",
            lambda word, rounds, data: (
                "" if word["answer"] == "clean" else "answered otherwise"
            ),
        ):
            (row,), waiting = self.made({sha: answered(sha) for sha in self.shas})
            self.assertEqual((len(Recordings([row]).waves), waiting), (1, []))
            self.assertEqual(self.made({self.shas[0]: answered(self.shas[0])})[0], [])
            self.assertEqual(
                self.made(
                    {
                        sha: {**answered(sha), "answer": answer}
                        for sha, answer in zip(
                            self.shas, ("clean", "a hum below"), strict=False
                        )
                    }
                ),
                ([], ["band x from 2 tracks: answered otherwise"]),
            )


class Lesson(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.held = tempfile.TemporaryDirectory()
        folder, draw = (Path(cls.held.name), np.random.default_rng(3))
        sf.write(folder / "a.wav", sung(12, 1e-05), RATE, subtype="FLOAT")
        sf.write(folder / "b.wav", sung(9, 0.01, 2), RATE, subtype="FLOAT")
        sf.write(folder / "c.wav", 0.5 * sung(15, 1e-05, 3), RATE, subtype="FLOAT")
        sf.write(
            folder / "hiss.wav",
            0.02 * draw.standard_normal((4 * 48000, 2)),
            48000,
            subtype="FLOAT",
        )
        sf.write(
            folder / "hum.wav",
            0.1 * np.sin(2 * np.pi * 200 * np.arange(6 * RATE) / RATE)
            + 0.0001 * draw.standard_normal(6 * RATE),
            RATE,
            subtype="FLOAT",
        )

        def row(kind, name, own):
            return {
                "kind": kind,
                "song": name,
                "track": "t",
                "file": str(folder / f"{name}.wav"),
                "why": "made",
                "headphones": "",
                "own_noise_db": own_noise(tensor(own), BY_RESTS).db,
            }

        cls.rows = [
            row(VOICE, "a", sung(12, 1e-05)),
            row(VOICE, "b", sung(9, 0.01, 2)),
            row(SOLO, "c", 0.5 * sung(15, 1e-05, 3)),
        ]
        cls.noises = [
            {
                "noise": name,
                "person": name,
                "half": LEARNING,
                "kind": name,
                "file": str(folder / f"{name}.wav"),
                "from": 0.0,
                "to": end,
                "top_hz": top,
            }
            for name, end, top in (("hiss", 4.0, 12000), ("hum", 6.0, None))
        ]

    @classmethod
    def tearDownClass(cls):
        cls.held.cleanup()

    def lesson(self, rows: list[dict] | None = None, **recipe) -> NoiseLesson:
        return NoiseLesson(
            Recordings(rows or self.rows, not_heard=reviewed),
            SteadyNoises(self.noises),
            LessonRecipe(**{**QUIET, "seconds": (4.0, 6.0), **recipe}),
            CPU,
        )

    def drawn(self, lesson: NoiseLesson, many: int) -> list:
        return [lesson.draw(np.random.default_rng([1, step])) for step in range(many)]

    def test_every_kind_is_drawn_and_drawn_the_same_again(self):
        lesson = self.lesson(
            compressed=0.5, gated=0.5, toned=0.5, dull=0.5, mono=0.5, lows=0.5
        )
        first, second = (self.drawn(lesson, 25), self.drawn(lesson, 25))
        self.assertEqual(len({made.notes["kind"] for made in first}), 3)
        for one, other in zip(first, second, strict=False):
            self.assertTrue(
                torch.equal(one.clean, other.clean)
                and torch.equal(one.noise, other.noise)
            )
            self.assertEqual(one.notes, other.notes)
            self.assertTrue(
                torch.isfinite(one.clean).all()
                and torch.isfinite(one.noise).all()
                and (one.limit > 0).all()
            )

    def dealt(self, steps: int = 60, once_s: float = 5.0, **recipe) -> NoiseLesson:
        voice, _, solo = (
            {**row, "sounds_s": 6.0, "once_s": once_s} for row in self.rows
        )
        rows = (
            [{**voice, "song": f"singer {at}"} for at in range(12)]
            + [{**solo, "song": f"player {at}", "once_s": 30.0} for at in range(4)]
            + [{**solo, "kind": BAND, "song": "a band", "once_s": 60.0}]
        )
        noises = [
            {**self.noises[at % 2], "noise": f"noise {at}", "person": f"person {at}"}
            for at in range(90)
        ]
        shares = {VOICE: 0.3, SOLO: 0.3, BAND: 0.2, MIX: 0.2}
        lesson = NoiseLesson(
            Recordings(rows, not_heard=reviewed),
            SteadyNoises(noises),
            LessonRecipe(
                **{
                    **QUIET,
                    "seconds": (1.0, 2.0),
                    "noise": 0.9,
                    "two": 0.4,
                    "laid_bands": 0.5,
                    "dealt": True,
                    "under": shares,
                    **recipe,
                }
            ),
            CPU,
        )
        lesson.deal(steps, 4.0, 1)
        return lesson

    def test_the_cards_say_what_every_example_is_made_of_and_nobody_is_heard_too_often(
        self,
    ):
        lesson = self.dealt()
        made = [
            lesson.draw(np.random.default_rng([1, step]), step) for step in range(60)
        ]
        for card, one in zip(lesson.cards, made, strict=False):
            self.assertEqual(one.notes["kind"], card.kind)
            self.assertEqual(
                one.notes["of"], [name for _, names in card.sounds for name in names]
            )
            self.assertEqual(
                [name for name, _ in one.notes["noise"]], list(card.noises)
            )
        self.assertEqual(
            Counter(card.kind for card in lesson.cards),
            {VOICE: 18, SOLO: 18, BAND: 12, MIX: 12},
        )
        self.assertEqual(
            Counter(len(card.noises) for card in lesson.cards), {0: 6, 1: 32, 2: 22}
        )
        self.assertLessEqual(max((times for times, *_ in lesson.heard)), 100)
        self.assertLessEqual(
            max(
                (
                    count
                    for name, count in Counter(
                        name for one in made for name in one.notes["of"]
                    ).items()
                    if name.startswith("singer")
                )
            ),
            6,
        )
        self.assertEqual(
            {
                len(names)
                for card in lesson.cards
                for whose, names in card.sounds
                if card.kind == BAND
            },
            {1, 2, 3, 4},
        )
        self.assertEqual(self.dealt().cards, lesson.cards)

    def test_a_noise_is_as_soft_as_the_voice_under_it_lets_it_be_asked_for(self):
        lesson = self.dealt()
        cards = [
            Card(VOICE, ((VOICE, (f"singer {at % 3}",)),), ("noise 0",))
            for at in range(300)
        ]
        lesson.haze_db = lambda row: {
            "singer 0": -90.0,
            "singer 1": -58.0,
            "singer 2": -20.0,
        }.get(row["song"], -60.0)
        mixed = Card(MIX, ((VOICE, ("singer 0",)), (SOLO, ("player 1",))), ("noise 0",))
        given = lesson.with_levels(
            [
                *cards,
                Card(SOLO, ((SOLO, ("player 1",)),), ("noise 0",)),
                replace(cards[0], noises=()),
                *[mixed] * 200,
            ],
            np.random.default_rng(2),
        )
        self.assertEqual([card.level_db for card in given[300:302]], [None, None])
        of = [np.array([card.level_db for card in given[at:300:3]]) for at in range(3)]
        for levels, least, soft in zip(
            of, (-60, -48, -30), (0.95, 0.95, 0.0), strict=False
        ):
            self.assertTrue(least <= levels.min() < least + 3 and levels.max() <= -25)
            self.assertAlmostEqual((levels < -40).mean(), soft, delta=0.12)
        with_players = np.array([card.level_db for card in given[302:]])
        self.assertGreaterEqual(with_players.min(), -52)
        self.assertAlmostEqual((with_players < -40).mean(), 12 / 27, delta=0.15)
        step, card = next(
            (
                (at, card)
                for at, card in enumerate(lesson.cards)
                if card.level_db is not None
            )
        )
        self.assertAlmostEqual(
            max(
                (
                    level
                    for _, level in lesson.draw(
                        np.random.default_rng([1, step]), step
                    ).notes["noise"]
                )
            ),
            card.level_db,
            delta=0.06,
        )

    def test_what_a_voice_brings_along_is_read_against_its_loud_singing(self):
        lesson, row = (self.lesson(self.rows[:1]), self.rows[0])
        loud = float(loud_power(lesson.clean.waves[row["file"]]))
        lesson.clean.own[row["file"]] = Own.even(
            np.full(OCTAVES, loud * 1e-06),
            np.ones(OCTAVES, bool),
            lesson.clean.own[row["file"]].cells,
        )
        self.assertAlmostEqual(lesson.haze_db(row), -60 + 10 * np.log10(4), delta=0.01)

    def test_a_list_with_too_few_real_seconds_teaches_nothing(self):
        with self.assertRaisesRegex(
            SystemExit,
            (
                "cannot teach 60 steps: voice: 30 places in the "
                "examples, and the 12 there are fill"
            ),
        ):
            self.dealt(once_s=0.05)
        with self.assertRaisesRegex(SystemExit, "a t: nobody counted its real seconds"):
            self.lesson(dealt=True).deal(4, 4.0, 1)
        with self.assertRaisesRegex(SystemExit, "not dealt yet"):
            self.lesson(dealt=True).draw(np.random.default_rng(1), 0)

    def test_a_sound_with_long_silences_is_heard_oftener_than_its_file_says(self):
        lesson, row = (
            self.lesson(self.rows[:1], noise=0.0, rest_s=(0.0, 0.0)),
            self.rows[0],
        )
        beat = 0.2 * torch.sin(2 * np.pi * 440 * torch.arange(RATE // 2) / RATE)
        lesson.clean.waves[row["file"]] = torch.zeros(1, 60 * RATE)
        for at in (5, 30):
            lesson.clean.waves[row["file"]][:, at * RATE : at * RATE + len(beat)] = beat
        told, draw = (lesson.clean.sounding(row, 4 * RATE), np.random.default_rng(5))
        windows = [
            lesson.clean.cut(row, lesson.start(row, 4 * RATE, draw), 4 * RATE, CPU)
            .abs()
            .amax(0)
            > 0
            for _ in range(200)
        ]
        self.assertAlmostEqual(told, 0.112, delta=0.01)
        self.assertGreater(told, 6 * (1 / 60))
        self.assertAlmostEqual(
            np.mean([float(there.float().mean()) for there in windows if there.any()]),
            told,
            delta=0.015,
        )

    def test_an_editors_silence_may_hold_a_hiss_and_stand_beside_open_rests(self):
        length, silent = (20 * RATE, lambda second: second % 4 >= 2)
        clean = torch.cat(
            [
                torch.full((2, RATE), 0.0 if silent(second) else 0.3)
                for second in range(20)
            ],
            1,
        )
        lesson, loud = (
            self.lesson(gated=1.0, silence_hisses=1.0, some_rests_open=1.0),
            clean.square().mean(),
        )
        plain, told = (self.lesson(gated=1.0), [])
        for number in range(40):
            gain, before = (
                one.gate(clean, loud, np.random.default_rng([5, number]))
                for one in (lesson, plain)
            )
            self.assertEqual(gain.shape, (length,))
            self.assertTrue((gain >= before - 1e-06).all())
            shut = [
                bool(gain[round((second + 1.98) * RATE)] < 0.5)
                for second in range(2, 20, 4)
                if before[round((second + 1.98) * RATE)] < 0.5
            ]
            told.append(
                (any(shut), not all(shut) if shut else False, float(gain.min()))
            )
        self.assertTrue(any((some and others for some, others, _ in told)))
        depths = [20 * np.log10(least) for some, _, least in told if some]
        self.assertTrue(min(depths) > -86 and max(depths) < -9.9)
        self.assertGreater(sum(depth < -40 for depth in depths), len(depths) / 2)

    def test_the_time_a_noise_stands_alone_is_told_with_the_gate_open(self):
        time, draw = (np.arange(6 * RATE) / RATE, np.random.default_rng(4))
        clean, noise = (
            tensor(np.where(time < 3, 0.1 * np.sin(2 * np.pi * 440 * time), 0)),
            tensor(0.001 * draw.standard_normal(len(time))),
        )
        for shuts, seconds in ((6.0, 3.0), (3.5, 0.5), (3.0, 0.0)):
            self.assertAlmostEqual(
                longest_s(
                    noise_alone(
                        clean,
                        noise,
                        torch.from_numpy((time < shuts).astype(np.float32)),
                    )
                ),
                seconds,
                delta=0.06,
            )
        self.assertEqual(
            longest_s(noise_alone(clean, 0 * noise, torch.ones(len(time)))), 0.0
        )

    def test_the_order_and_the_sound_of_the_examples_do_not_hang_on_the_rule_for_gates(
        self,
    ):
        noisy = {
            "noise": 1.0,
            "noise_db": (-45.0, -40.0),
            "gated": 0.7,
            "toned": 0.5,
            "mono": 0.5,
        }
        for one, other in zip(
            self.drawn(self.lesson(self.rows[:1], **noisy), 10),
            self.drawn(self.lesson(self.rows[:1], **noisy, gated_alone_s=0.3), 10),
            strict=False,
        ):
            self.assertTrue(
                torch.equal(one.clean, other.clean)
                and torch.equal(one.noise, other.noise)
                and torch.equal(one.counted, other.counted)
            )
            self.assertEqual(one.notes, other.notes)
            self.assertIsNone(one.alone)
            self.assertEqual(other.alone is not None, other.notes.get("gated", 0) > 0)

    def test_nothing_is_asked_where_a_gate_leaves_the_noise_nowhere_alone(self):
        with tempfile.TemporaryDirectory() as held:
            asked = {}
            for name, seconds in (("as it is", 0.0), ("never alone", 0.3)):
                recipe = {
                    "noise": 1.0,
                    "noise_db": (-45.0, -40.0),
                    "gated": 1.0,
                    "gated_alone_s": seconds,
                }
                folder = Path(held) / name
                folder.mkdir()
                run = LoudnessRun(
                    folder,
                    LoudnessPlan(4, 4, 5, 0.001, 2, 5, 100, SMALL, recipe),
                    CPU,
                    0,
                )
                lesson = self.lesson(self.rows[:1], **recipe)
                for step in range(5):
                    run.fill(lesson, step)
                if seconds == 0.3:
                    for index, slot in enumerate(run.slots):
                        run.slots[index] = (
                            *slot[:6],
                            (
                                None
                                if index == 0
                                else torch.full(
                                    (slot[0].shape[-1] // ALONE_STEP,), index == 1
                                )
                            ),
                        )
                asked[name] = []
                for run.step in range(4):
                    *_, truth = run.batch()
                    asked[name] += zip(
                        np.random.default_rng([run.plan.seed, 1, run.step])
                        .choice(5, 4, replace=False)
                        .tolist(),
                        truth.counted.flatten(1).sum(1).tolist(),
                        truth.limit.isinf().flatten(1).all(1).tolist(),
                        strict=False,
                    )
        for (slot, whole, _), (_, few, nothing_held) in zip(
            *asked.values(), strict=False
        ):
            self.assertEqual(few, whole if slot < 2 else 0.0)
            self.assertTrue(slot < 2 or nothing_held)
        self.assertGreater(sum((few for _, few, _ in asked["never alone"])), 0)
        self.assertGreater(
            sum((whole for slot, whole, _ in asked["as it is"] if slot > 1)), 0
        )

    def test_a_run_goes_on_where_it_stopped(self):
        with tempfile.TemporaryDirectory() as held:
            ended = []
            for name, stops in (("whole", (4,)), ("twice", (2, 4))):
                folder = Path(held) / name
                folder.mkdir()
                for stop in stops:
                    run = LoudnessRun(
                        folder,
                        LoudnessPlan(4, 2, 3, 0.001, 2, 5, 100, SMALL),
                        CPU,
                        0,
                    )
                    run.go(self.lesson(), 1e9, stop)
                ended.append(run.model.state_dict())
                steps = (folder / "examples.jsonl").read_text(encoding="utf-8")
                self.assertEqual(
                    [json.loads(line)["step"] for line in steps.splitlines()],
                    [0, 1, 2, 3],
                )
                starts = (folder / "starts.jsonl").read_text(encoding="utf-8")
                self.assertEqual(len(starts.splitlines()), len(stops))
                self.assertIn("noises", json.loads(starts.splitlines()[0]))
            whole, twice = ended
            for name, value in whole.items():
                self.assertTrue(torch.allclose(value, twice[name], atol=1e-5), name)

    def test_a_run_deals_its_examples_before_the_first_step(self):
        with tempfile.TemporaryDirectory() as held:
            plan = LoudnessPlan(60, 2, 3, 0.001, 2, 5, 100, {**SMALL, "turned": True})
            run = LoudnessRun(Path(held), plan, CPU, 0)
            lesson = self.dealt()
            lesson.cards = []
            run.go(lesson, 1e9, 2)
            self.assertEqual((len(lesson.cards), run.step), (60, 2))
            starts = (Path(held) / "starts.jsonl").read_text(encoding="utf-8")
            self.assertTrue(json.loads(starts)["heard most"])

    def test_a_noisy_recording_teaches_nothing_and_a_clean_one_does(self):
        for rows, taught in ((self.rows[:1], True), (self.rows[1:2], False)):
            made = self.drawn(self.lesson(rows, noise=1.0, noise_db=(-45.0, -40.0)), 8)
            self.assertEqual(
                bool(sum(float(one.counted[4:].mean()) for one in made) > 0.5), taught
            )

    def test_the_noise_lies_as_far_under_the_sound_as_was_told(self):
        for made in self.drawn(
            self.lesson(
                self.rows[:1],
                noise=1.0,
                two=0.0,
                moving=0.0,
                noise_db=(-40.0, -40.0),
                noise_tone_db=0.0,
            ),
            8,
        ):
            if made.notes["noise"][0][0] == "hiss":
                self.assertAlmostEqual(
                    float(
                        10
                        * torch.log10(
                            made.noise.square().mean() / loud_power(made.clean)
                        )
                    ),
                    -40.0,
                    delta=1.5,
                )

    def test_a_band_is_laid_together_from_single_instruments_with_the_noise_of_each(
        self,
    ):
        rows = [
            {**self.rows[0], "kind": SOLO},
            self.rows[2],
            {**self.rows[0], "kind": BAND},
        ]
        made = self.drawn(
            self.lesson(
                rows,
                noise=0.0,
                under={BAND: 1.0},
                laid_bands=1.0,
                laid_db=(0.0, 0.0),
                varispeed=0.0,
            ),
            6,
        )
        self.assertEqual({tuple(sorted(one.notes["of"])) for one in made}, {("a", "c")})
        alone = self.drawn(
            self.lesson(
                rows, noise=0.0, under={BAND: 1.0}, laid_bands=0.0, varispeed=0.0
            ),
            6,
        )
        self.assertEqual({tuple(one.notes["of"]) for one in alone}, {("a",)})

        def lowest(many):
            return np.median(
                [
                    float((one.limit[8] / one.clean.square().mean()).median())
                    for one in many
                ]
            )

        self.assertGreater(lowest(made), lowest(alone))

    def test_nothing_laid_is_nothing_counted_and_the_limit_stands_over_the_own_noise(
        self,
    ):
        for made in self.drawn(
            self.lesson(self.rows[1:2], noise=0.0, varispeed=0.0), 4
        ):
            self.assertEqual(float(made.noise.abs().max()), 0.0)
            self.assertEqual(float(made.counted.sum()), 0.0)
            own = octave_powers(made.clean[:, int(1.4 * RATE) :])
            quiet = own[8].quantile(0.1) / 8000 * RATE / 2
            self.assertAlmostEqual(
                float(10 * torch.log10(made.limit[8].median() / quiet)), 10.0, delta=2.5
            )

    def test_without_rests_none_is_left(self):
        for wanted in (0.0, 1.0):
            made = self.drawn(
                self.lesson(
                    self.rows[:1], noise=0.0, without_rests=wanted, rest_s=(0.0, 0.0)
                ),
                4,
            )
            for one in made:
                level = octave_powers(one.clean, RATE // 50)[2:].sum(0)
                self.assertEqual(
                    float((level < level.max() * 0.0001).float().mean()) < 0.03,
                    bool(wanted),
                )

    def test_the_end_of_a_noise_moves_with_its_pitch(self):
        tops = {
            made.notes["noise"][0][0]: made.top_hz
            for made in self.drawn(
                self.lesson(noise=1.0, two=0.0, noise_varispeed=0.0), 12
            )
        }
        self.assertEqual(tops, {"hiss": 12000, "hum": RATE})

    def test_above_the_end_of_a_clean_recording_nothing_is_asked(self):
        rows = [{**self.rows[0], "top_hz": 9000}]
        self.assertEqual(
            {
                made.top_hz
                for made in self.drawn(
                    self.lesson(rows, varispeed=0.0, noise_varispeed=0.0, noise=1.0), 6
                )
            },
            {9000.0},
        )

    def test_noises_are_drawn_by_their_share(self):
        many = Counter(
            (
                name
                for made in self.drawn(
                    self.lesson(self.rows[:1], noise=1.0, two=0.0), 30
                )
                for name, _ in made.notes["noise"]
            )
        )
        self.assertGreater(min(many["hiss"], many["hum"]), 7)


if __name__ == "__main__":
    unittest.main()
