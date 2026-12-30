# ruff: noqa: PLR2004
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.noise_laid import (
    BAND,
    BREATH,
    MIX,
    MOST_OF_ONE_SONG,
    SOLO,
    VOICE,
    NoiseLaid,
    NoiseRecipe,
    capped,
    measured_floor,
    surely_clean,
)
from musetric_toolkit.stem_sources.clean.take_noise import as_it_is_heard
from musetric_toolkit.stem_sources.clean.train_noise import NoisePlan, NoiseRun
from musetric_toolkit.stem_training.cleaner import squeezed
from musetric_toolkit.stem_training.noise_taker import (
    NoiseTaker,
    NoiseTakerConfig,
    backward,
    begun_from,
    errors_by_level,
    near_the_noise,
    over_the_seams,
    sung_loud,
    taken_whole,
)
from musetric_toolkit.stem_training.song_unet import BINS, RATE
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog

setUpModule = use_catalog

SMALL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "song_width": 16,
    "song_heads": 2,
    "song_depth": 1,
    "frames": 48,
}
CPU = torch.device("cpu")


class Sounds:

    def __init__(self) -> None:
        draw = torch.Generator().manual_seed(1)
        self.waves = {
            name: 0.1
            * torch.randn(1, 20 * RATE, generator=draw)
            * (torch.arange(20 * RATE) // RATE % 3 > 0)
            for name in ("sung", "played", "held", "whole")
        }

        def row(kind, name, song, **more):
            return {"kind": kind, "song": song, "file": name, "own_db": -80, **more}

        self.by_kind = {
            VOICE: {"a": [row(VOICE, "sung", "a")]},
            BAND: {"a": [row(BAND, "played", "a")], "c": [row(BAND, "whole", "c")]},
            SOLO: {"b": [row(SOLO, "held", "b", held=True)]},
            MIX: {},
        }
        self.songs, self.whole = (
            {"a": {VOICE: self.by_kind[VOICE]["a"], BAND: self.by_kind[BAND]["a"]}},
            ["a"],
        )

    def cut(
        self, row: dict, start: int, length: int, device: torch.device
    ) -> torch.Tensor:
        wave = self.waves[row["file"]][:, start : start + length]
        return (
            torch.nn.functional.pad(wave, (0, length - wave.shape[1]))
            .expand(2, -1)
            .to(device)
        )

    def length(self, row: dict) -> int:
        return 20 * RATE


class Noises:

    def __init__(self) -> None:
        draw = torch.Generator().manual_seed(2)
        self.tracks = {
            "n lead": [torch.randn(1, RATE // 2, generator=draw) for _ in range(3)],
            "m lead": [torch.randn(1, RATE, generator=draw)],
        }
        self.seconds, self.share = (
            {"n lead": 1.5, "m lead": 1.0},
            {"n lead": 1.2, "m lead": 1.0},
        )


def laid(**recipe) -> NoiseLaid:
    return NoiseLaid(Sounds(), Noises(), NoiseRecipe(seconds=(3.0, 5.0), **recipe), CPU)


class Examples(unittest.TestCase):

    def test_every_kind_is_drawn_and_nothing_breaks(self):
        examples, kinds = (laid(), set())
        for step in range(40):
            made = examples.draw(np.random.default_rng([1, step]))
            kinds.add(made.notes["kind"])
            self.assertEqual(made.clean.shape, made.noise.shape)
            self.assertTrue(
                torch.isfinite(made.clean).all() and torch.isfinite(made.noise).all()
            )
            self.assertEqual(
                made.floor.shape, (made.clean.shape[1] // RATE + 1, BINS + 1)
            )
        self.assertEqual(kinds, {VOICE, BAND, SOLO, MIX})

    def test_a_whole_song_is_laid_from_two_songs_as_well(self):
        examples, seen = (
            laid(under={VOICE: 0.0, BAND: 0.0, MIX: 1.0}, one_song=0.5),
            set(),
        )
        for step in range(24):
            seen.add(examples.draw(np.random.default_rng([2, step])).notes["of"])
        self.assertIn("a", seen)
        self.assertIn("a + c", seen)

    def test_one_song_is_never_more_than_its_share_of_the_noises(self):
        shares = capped(
            {"g lead": 9.0, "g band": 3.0, **{f"n{at} lead": 1.0 for at in range(8)}},
            {
                "g lead": "g",
                "g band": "g",
                **{f"n{at} lead": f"n{at}" for at in range(8)},
            },
        )
        self.assertAlmostEqual(
            (shares["g lead"] + shares["g band"]) / sum(shares.values()),
            MOST_OF_ONE_SONG,
        )
        self.assertEqual(shares["n0 lead"], 1.0)

    def test_a_sound_that_is_not_surely_clean_is_refused(self):
        row = {
            "kind": VOICE,
            "song": "a",
            "track": "lead",
            "own_db": -70.0,
            "why": "black in every pause",
            "seen_under": "dark between the partials",
        }
        self.assertEqual(surely_clean([row]), [row])
        self.assertEqual(len(surely_clean([{**row, "kind": BAND, "own_db": None}])), 1)
        without = {name: value for name, value in row.items() if name != "seen_under"}
        for wrong in (
            {**row, "own_db": -64.0},
            {**row, "kind": SOLO, "own_db": -50.0},
            without,
            {**row, "kind": BAND, "seen_under": ""},
            {**row, "why": ""},
            {**row, "kind": BAND, "why": ""},
        ):
            with self.assertRaises(SystemExit):
                surely_clean([wrong])

    def test_a_noise_that_follows_the_voice_is_loudest_where_it_is(self):
        examples = laid(follows=1.0, rested=0.0)
        clean = 0.0001 * torch.ones(2, 12 * RATE)
        clean[:, 3 * RATE : 6 * RATE] = 0.1
        for seed in range(6):
            gain = examples.follow(
                clean, torch.tensor(0.01), np.random.default_rng(seed)
            )
            self.assertGreater(float(gain[4 * RATE]), 0.99)
            self.assertLess(float(gain[9 * RATE]), 0.65)
            self.assertGreater(float(gain.min()), 0.09)
        self.assertTrue(
            all(
                "follows" in made.notes
                for seed in range(4)
                if (made := examples.draw(np.random.default_rng(seed))).notes.get(
                    "noise"
                )
            )
        )

    def test_a_singer_breathes_before_a_phrase_and_the_phrase_stays(self):
        examples = laid(breathed=1.0)
        examples.breaths = [examples.clean.by_kind[VOICE]["a"][0]]
        voice = torch.zeros(2, 12 * RATE)
        voice[:, 3 * RATE : 5 * RATE] = voice[:, 8 * RATE : 10 * RATE] = (
            0.1 * torch.randn(2, 2 * RATE, generator=torch.Generator().manual_seed(5))
        )
        heard = 0
        for seed in range(8):
            out = examples.breathing(voice, np.random.default_rng(seed))
            self.assertTrue(
                torch.equal(out[:, 3 * RATE : 5 * RATE], voice[:, 3 * RATE : 5 * RATE])
            )
            self.assertEqual(float(out[:, 10 * RATE :].abs().max()), 0)
            heard += float(out[:, 6 * RATE : 8 * RATE].abs().max()) > 0.0001
        self.assertGreater(heard, 3)
        self.assertTrue(
            torch.equal(laid().breathing(voice, np.random.default_rng(0)), voice)
        )

    def test_a_noise_is_pressed_down_under_the_voice_and_comes_back(self):
        examples = laid(ducked=1.0, rested=0.0)
        clean = 0.0001 * torch.ones(2, 12 * RATE)
        clean[:, 3 * RATE : 6 * RATE] = 0.1
        for seed in range(6):
            gain = examples.duck(clean, torch.tensor(0.01), np.random.default_rng(seed))
            self.assertGreater(float(gain[2 * RATE]), 0.99)
            self.assertLess(float(gain[5 * RATE]), 0.75)
            self.assertGreater(float(gain.min()), 0.09)
            self.assertGreater(float(gain[-RATE]), 0.9)

    def test_the_hum_keeps_its_own_loudness(self):
        for name, level in (("hum of a room", -22.0), ("hiss", -40.0)):
            examples = laid(
                noise=1.0,
                noise_db=(-40.0, -40.0),
                hum_db=(-22.0, -22.0),
                two=0.0,
                moving=0.0,
                broken=0.0,
            )
            examples.one_noise = lambda length, draw, lines=True, name=name: (
                torch.ones(2, length),
                name,
            )
            noise, _ = examples.noise(RATE, torch.tensor(1.0), np.random.default_rng(0))
            self.assertAlmostEqual(
                float(20 * torch.log10(noise.abs().max())), level, delta=0.1
            )

    def test_a_compressor_presses_the_loud_and_lets_the_rests_be(self):
        examples = laid(work_db=(10.0, 10.0))
        voice = torch.zeros(2, 6 * RATE)
        times = torch.arange(2 * RATE) / RATE
        voice[:, 2 * RATE : 4 * RATE] = 0.2 * torch.sin(2 * torch.pi * 220 * times)
        for seed in range(4):
            gain = 20 * torch.log10(
                examples.compressor(voice, np.random.default_rng(seed))
            )
            self.assertLess(float(gain[: 2 * RATE - 100].abs().max()), 0.01)
            self.assertAlmostEqual(
                float(gain[3 * RATE : 4 * RATE - 100].mean()), -10, delta=2
            )
            self.assertLess(float(gain[4 * RATE + RATE :].abs().max()), 0.5)

    def test_the_noise_goes_through_the_compressor_of_its_voice(self):
        examples = laid(
            under={VOICE: 1.0},
            noise=1.0,
            compressed=1.0,
            together=1.0,
            rested=0.0,
            gated=0.0,
            pressed=0.0,
            quiet=0.0,
            behind=0.0,
        )
        made = [examples.draw(np.random.default_rng(seed)) for seed in range(6)]
        self.assertTrue(
            all(
                one.notes.get("noise too")
                for one in made
                if "compressed" in one.notes and float(one.noise.abs().max()) > 0
            )
        )
        self.assertTrue(any("compressed" in one.notes for one in made))

    def test_a_room_rings_after_the_voice_and_belongs_to_it(self):
        examples = laid(roomed=1.0)
        examples.rooms = [
            torch.randn(2, RATE, generator=torch.Generator().manual_seed(9))
            * torch.exp(-6 * torch.arange(RATE) / RATE)
        ]
        voice = torch.zeros(2, 6 * RATE)
        voice[:, 2 * RATE : 3 * RATE] = 0.1 * torch.randn(
            2, RATE, generator=torch.Generator().manual_seed(5)
        )
        for seed in range(4):
            out = examples.in_a_room(voice, np.random.default_rng(seed))
            self.assertLess(float(out[:, : 2 * RATE - 100].abs().max()), 1e-05)
            self.assertGreater(
                float(out[:, 3 * RATE : 3 * RATE + RATE // 4].abs().max()), 1e-05
            )
        self.assertTrue(
            torch.equal(laid().in_a_room(voice, np.random.default_rng(0)), voice)
        )

    def test_strokes_of_a_clean_instrument_come_back_on_a_beat(self):
        examples = laid(beaten=1.0, beaten_db=(-40.0, -40.0))
        for seed in range(6):
            made = examples.beat(20 * RATE, np.random.default_rng(seed))
            loud = made.square().mean(0).unfold(0, 220, 220).mean(1)
            self.assertAlmostEqual(
                20 * np.log10(float(loud.max().sqrt())), -40, delta=4
            )
            self.assertLess(float((loud > loud.max() * 1e-06).float().mean()), 0.95)
            shape = np.fft.irfft(
                np.abs(
                    np.fft.rfft(
                        np.r_[
                            (loud.numpy() > loud.max().item() / 100).astype(float),
                            np.zeros(len(loud)),
                        ]
                    )
                )
                ** 2
            )
            nearest, furthest = (
                round(60 / 220 * RATE / 220) - 2,
                round(4 * 60 / 55 * RATE / 220) + 2,
            )
            self.assertGreater(shape[nearest:furthest].max() / shape[0], 0.6)

    def test_one_line_of_a_recorded_hum_is_slowed_and_keeps_its_unsteadiness(self):
        examples = laid(one_line=1.0, one_line_hz=(90.0, 110.0))
        at = torch.arange(3 * RATE) / RATE
        wander = 1 + 0.2 * torch.sin(2 * np.pi * 0.7 * at)
        hum = sum(
            0.1 * wander * torch.sin(2 * np.pi * hertz * at)
            for hertz in (150, 250, 350, 450, 550)
        )[None]
        examples.noises.tracks, examples.noises.seconds, examples.noises.share = (
            {"hum x": [hum]},
            {"hum x": 3.0},
            {"hum x": 1.0},
        )
        for seed in range(8):
            wave, name = examples.one_noise(30 * RATE, np.random.default_rng(seed))
            self.assertTrue(name.startswith("hum, one line"))
            power = torch.fft.rfft(wave[0]).abs().square()
            hertz = torch.fft.rfftfreq(wave.shape[1], 1 / RATE)
            loudest = float(hertz[power.argmax()])
            self.assertTrue(85 < loudest < 115)
            near = (hertz > loudest - 8) & (hertz < loudest + 8)
            self.assertGreater(
                float(power[near].sum() / power[hertz < 200].sum()), 0.98
            )
            self.assertLess(float(power[power.argmax()] / power[near].sum()), 0.9)

    def test_single_lines_lie_under_voices_only_when_asked(self):
        for kind, lines in ((VOICE, True), (SOLO, False)):
            examples = laid(
                under={
                    VOICE: float(kind == VOICE),
                    BAND: float(kind == SOLO),
                    MIX: 0.0,
                },
                solo=1.0,
                noise=1.0,
                one_line=1.0,
                lines_in_voices_only=True,
            )
            at = torch.arange(3 * RATE) / RATE
            hum = sum(
                0.1 * torch.sin(2 * np.pi * hertz * at) for hertz in (150, 250, 350)
            )[None]
            examples.noises.tracks, examples.noises.seconds, examples.noises.share = (
                {"hum x": [hum]},
                {"hum x": 3.0},
                {"hum x": 1.0},
            )
            names = [
                name
                for seed in range(4)
                for name, _ in examples.draw(np.random.default_rng(seed)).notes["noise"]
            ]
            self.assertEqual(
                {name.startswith("hum, one line") for name in names}, {lines}
            )

    def test_a_passing_noise_begins_and_ends_inside(self):
        examples = laid(passing=1.0, passing_s=(1.0, 4.0))
        for seed in range(12):
            wave, _ = examples.one_noise(40 * RATE, np.random.default_rng(seed))
            sounds = torch.nonzero(wave.abs().amax(0) > 0)
            self.assertTrue(0.4 * RATE < int(sounds[-1] - sounds[0]) < 4.1 * RATE)

    def test_held_notes_of_an_instrument_are_steady_and_no_noise(self):
        examples = laid(
            under={VOICE: 1.0, BAND: 0.0, MIX: 0.0},
            noise=0.0,
            held_notes=1.0,
            noise_varispeed=0.0,
            passing_s=(3.0, 5.0),
        )
        self.assertEqual(examples.steady, [])
        at = torch.arange(20 * RATE) / RATE
        examples.clean.waves["held"] = (
            0.1 * torch.sin(2 * np.pi * 330 * at) * (at % 5 < 3)
            + 0.1 * torch.sin(2 * np.pi * 440 * at) * (at % 5 >= 3)
        )[None]
        row = examples.clean.by_kind[SOLO]["b"][0]
        examples.steady = [(row, examples.held_in(row))]
        self.assertEqual(len(examples.steady[0][1]), 8)
        lengths = []
        for seed in range(8):
            note = examples.held_note(np.random.default_rng(seed))
            power = torch.fft.rfft(note[0]).abs().square()
            loudest = float(torch.fft.rfftfreq(note.shape[1], 1 / RATE)[power.argmax()])
            self.assertLess(min(abs(loudest - 330), abs(loudest - 440)), 3)
            lengths.append(note.shape[1] / RATE)
        self.assertGreater(min(lengths), 1.5)
        self.assertGreater(max(lengths), 3.0)
        made = examples.draw(np.random.default_rng(1))
        self.assertTrue(made.notes["held notes"])
        self.assertEqual(float(made.noise.abs().max()), 0)

    def test_long_held_notes_are_low_and_last(self):
        examples = laid(
            under={VOICE: 1.0, BAND: 0.0, MIX: 0.0},
            noise=0.0,
            held_notes=1.0,
            held_long=1.0,
        )
        at = torch.arange(20 * RATE) / RATE
        examples.clean.waves["held"] = (
            0.1 * torch.sin(2 * np.pi * 330 * at) * (at % 5 < 2)
            + 0.1 * torch.sin(2 * np.pi * 1500 * at) * (at % 5 >= 2)
        )[None]
        row = examples.clean.by_kind[SOLO]["b"][0]
        examples.steady = [(row, examples.held_in(row))]
        examples.slowed = [(row, examples.long_in(examples.steady[0][1]))]
        self.assertEqual(
            (len(examples.steady[0][1]), len(examples.slowed[0][1])), (8, 4)
        )
        for seed in range(8):
            note = examples.long_note(np.random.default_rng(seed))
            power = torch.fft.rfft(note[0]).abs().square()
            loudest = float(torch.fft.rfftfreq(note.shape[1], 1 / RATE)[power.argmax()])
            self.assertTrue(44 < loudest < 201)
            self.assertTrue(2.95 < note.shape[1] / RATE < 8.05)
        made = examples.draw(np.random.default_rng(1))
        self.assertTrue(made.notes["held notes"])
        self.assertEqual(float(made.noise.abs().max()), 0)

    def test_long_breaths_stay_voice_and_the_noise_lies_under_them(self):
        examples = laid(
            long_breaths=1.0,
            long_breath_s=(0.7, 0.9),
            noise=1.0,
            two=0.0,
            moving=0.0,
            broken=0.0,
        )
        examples.breaths = [
            {"kind": BREATH, "song": "breaths", "file": "whole", "own_db": -80}
        ]
        voice = examples.clean.waves["sung"].expand(2, -1)[:, : 12 * RATE]
        loud = voice.square().mean()
        made, level = examples.long_breaths(voice, loud, np.random.default_rng(3))
        added = made - voice
        self.assertTrue(-55 <= level <= -45)
        sounds = added.square().mean(0).sqrt() > 0
        self.assertGreater(float(sounds.float().sum()) / RATE, 0.6)
        self.assertEqual(float(added[:, voice.abs().amax(0) > 0].abs().max()), 0)
        _kept, none = examples.long_breaths(
            torch.randn(2, 3 * RATE) * 0.1, torch.tensor(0.01), np.random.default_rng(3)
        )
        self.assertIsNone(none)

    def test_strokes_are_no_noise_and_change_nothing_when_they_are_off(self):
        plain, same, beaten = (
            laid(under={VOICE: 1.0, BAND: 0.0, MIX: 0.0}, noise=0.0, **more)
            for more in ({}, {"beaten": 0.0}, {"beaten": 1.0})
        )
        for seed in range(4):
            first, second, third = (
                examples.draw(np.random.default_rng(seed))
                for examples in (plain, same, beaten)
            )
            self.assertTrue(torch.equal(first.clean, second.clean))
            self.assertTrue(third.notes["beaten"])
            self.assertEqual(float(third.noise.abs().max()), 0)

    def test_a_low_end_comes_with_the_loud_singing_and_not_with_what_is_soft(self):
        examples = laid(low_end=1.0, low_end_db=(-20.0, -20.0))
        examples.low_ends = [examples.clean.by_kind[BAND]["c"][0]]
        examples.clean.waves["whole"] = torch.randn(
            1, 20 * RATE, generator=torch.Generator().manual_seed(7)
        )
        sung = torch.zeros(2, 12 * RATE)
        (
            sung[:, 3 * RATE : 5 * RATE],
            sung[:, 6 * RATE : 7 * RATE],
            sung[:, 8 * RATE : 10 * RATE],
        ) = (0.1, 0.07, 0.005)
        for seed in range(4):
            low = examples.low_end(sung, np.random.default_rng(seed))
            loud, less, soft = (
                float(
                    low[:, int((at + 0.1) * RATE) : int((at + 0.9) * RATE)]
                    .square()
                    .mean()
                    .sqrt()
                )
                for at in (3, 6, 8)
            )
            self.assertAlmostEqual(20 * np.log10(loud / 0.1), -20, delta=1.5)
            self.assertAlmostEqual(20 * np.log10(loud / less), 3.1, delta=1.5)
            self.assertLess(soft, 1e-06)
            self.assertLess(float(low[:, 11 * RATE :].abs().max()), 1e-06)

    def test_a_breath_and_an_echo_get_no_low_end(self):
        examples = laid(low_end=1.0, roomed=0.0)
        examples.low_ends = [examples.clean.by_kind[BAND]["c"][0]]
        sung, breath = (torch.zeros(2, 12 * RATE), torch.zeros(2, 12 * RATE))
        sung[:, 4 * RATE : 8 * RATE], breath[:, 2 * RATE : 3 * RATE] = (0.1, 0.05)
        examples.breathing = lambda voice, draw: voice + breath
        made = examples.as_a_singer(sung, np.random.default_rng(1)) - sung - breath
        self.assertLess(float(made[:, : 3 * RATE].abs().max()), 1e-06)
        self.assertGreater(float(made[:, 5 * RATE : 7 * RATE].abs().max()), 1e-05)

    def test_the_lows_of_a_noise_are_raised_and_the_rest_stays(self):
        plain, raised = (
            laid(lows=lows, noise_varispeed=0.0, apart=0.0, two=0.0).one_noise(
                12 * RATE, np.random.default_rng(3)
            )[0]
            for lows in (0.0, 1.0)
        )
        hertz = torch.fft.rfftfreq(12 * RATE, 1 / RATE)

        def power(wave, low, high):
            return float(
                torch.fft.rfft(wave[0])
                .abs()
                .square()[(hertz >= low) & (hertz < high)]
                .sum()
            )

        self.assertGreater(power(raised, 20, 60), power(plain, 20, 60))
        self.assertAlmostEqual(
            power(raised, 400, 8000) / power(plain, 400, 8000), 1, delta=0.05
        )

    def test_the_floor_is_measured_on_the_finished_example(self):
        made = laid(measured=1.0).draw(np.random.default_rng(1))
        self.assertIsNone(made.floor)
        self.assertEqual(float(made.known[0]), 1.0)
        told = [
            float(
                laid(measured=0.5, noise=0.0).draw(np.random.default_rng(seed)).known[0]
            )
            for seed in range(12)
        ]
        self.assertEqual(set(told), {0.0, 1.0})
        draw, time = (torch.Generator().manual_seed(4), torch.arange(30 * RATE) / RATE)
        noise = 0.003 * torch.randn(2, 30 * RATE, generator=draw)
        sung = sum(
            torch.sin(2 * torch.pi * 220 * order * time) / order
            for order in range(1, 9)
        ) * (time % 5 < 3.5)
        floor, known = measured_floor((noise + sung).T.numpy(), True)
        self.assertEqual(floor.shape, (31, BINS + 1))
        self.assertGreater(float(known.mean()), 0.9)
        true = float(noise.square().mean())
        self.assertAlmostEqual(
            10 * np.log10(float(np.median(floor[5:25, 60:900])) / true), 0, delta=1.5
        )

    def test_no_noise_is_asked_where_none_was_laid(self):
        examples = laid(noise=0.0)
        for step in range(6):
            self.assertEqual(
                float(examples.draw(np.random.default_rng(step)).noise.abs().max()), 0
            )

    def test_a_gate_shuts_the_noise_together_with_the_voice(self):
        examples = laid(gated=1.0, rested=0.0)
        clean = torch.zeros(2, 12 * RATE)
        clean[:, 3 * RATE : 6 * RATE] = 0.1
        for seed in range(6):
            gain = examples.gate(clean, torch.tensor(0.01), np.random.default_rng(seed))
            self.assertEqual(float(gain[3 * RATE + RATE // 5 : 6 * RATE].min()), 1.0)
            self.assertLess(float(gain[: 2 * RATE].max()), 0.4)
            self.assertLess(float(gain[8 * RATE :].max()), 0.4)
        self.assertTrue(
            any(
                "gated" in examples.draw(np.random.default_rng(seed)).notes
                for seed in range(4)
            )
        )
        self.assertFalse(
            any(
                "gated" in laid().draw(np.random.default_rng(seed)).notes
                for seed in range(4)
            )
        )

    def test_the_noise_lies_within_its_levels(self):
        examples = laid(
            noise=1.0,
            two=0.0,
            moving=0.0,
            broken=0.0,
            pressed=0.0,
            toned=0.0,
            dull=0.0,
            rested=0.0,
            quiet=0.0,
            behind=0.0,
            second=0.0,
        )
        for step in range(12):
            made = examples.draw(np.random.default_rng(step))
            under = 10 * np.log10(
                float(made.noise.square().mean() / made.clean.square().mean())
            )
            self.assertTrue(-64 < under < -14, under)


class Network(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.model = NoiseTaker(NoiseTakerConfig(**SMALL))
        self.wave = 0.1 * torch.randn(2, 3 * RATE)

    def test_it_takes_nothing_at_first(self):
        self.assertLess(float(self.model.noise_in(self.wave).abs().max()), 1e-06)

    def test_it_begins_from_other_weights_with_an_empty_output(self):
        weights = {
            name.replace("enter.cells.", "enter."): (
                value + 1 if "head" not in name else value
            )
            for name, value in self.model.state_dict().items()
            if not name.startswith("enter.floor")
        }
        begun_from(self.model, weights)
        self.assertTrue(
            torch.equal(
                self.model.state_dict()["enter.cells.weight"], weights["enter.weight"]
            )
        )
        self.assertLess(float(self.model.noise_in(self.wave).abs().max()), 1e-06)

    def test_it_goes_on_whole_from_weights_of_its_own(self):
        with torch.no_grad():
            for value in self.model.parameters():
                value.add_(0.01)
        other = NoiseTaker(self.model.config)
        begun_from(other, self.model.state_dict())
        self.assertTrue(
            all(
                (
                    torch.equal(value, other.state_dict()[name])
                    for name, value in self.model.state_dict().items()
                )
            )
        )

    def test_its_parts_add_up_and_a_floor_changes_what_it_says(self):
        for parameter in self.model.parameters():
            torch.nn.init.normal_(parameter, 0, 0.05)
        parts = torch.stack((0.3 * self.wave, 0.7 * self.wave))
        floors = torch.full((4, BINS + 1), 0.0001)
        taken = self.model.noise_in(
            self.wave, torch.cat((self.wave[None], parts)), floors, torch.ones(4)
        )
        self.assertLess(float((taken[0] - taken[1:].sum(0)).abs().max()), 1e-05)
        self.assertGreater(
            float((taken[0] - self.model.noise_in(self.wave)[0]).abs().max()), 1e-06
        )

    def test_only_what_is_taken_almost_whole_is_taken_whole(self):
        masks = torch.tensor(
            [0.0, 0.5, 0.95, 0.98, 1.02, 0.99 + 0.02j, 0.99 + 0.1j],
            dtype=torch.complex64,
        )
        self.assertTrue(torch.equal(taken_whole(masks, 0.0), masks))
        self.assertEqual(
            (taken_whole(masks, 30.0) == 1).tolist(),
            [False, False, False, True, True, True, False],
        )

    def test_the_cut_of_a_recording_leaves_the_rumble_whole_and_the_sum_of_the_stems(
        self,
    ):
        time, inner = (np.arange(12 * RATE) / RATE, slice(3 * RATE, 9 * RATE))
        for hertz, kept in (
            (10.0, 0.0),
            (17.5, 0.0),
            (20.5, 1.0),
            (24.0, 1.0),
            (440.0, 1.0),
        ):
            tone = 0.3 * np.sin(2 * np.pi * hertz * time)[:, None]
            self.assertAlmostEqual(
                float(np.abs(as_it_is_heard(tone, RATE)[inner]).max() / 0.3),
                kept,
                delta=0.01,
            )
        draw = np.random.default_rng(1)
        one, other = (
            np.cumsum(draw.normal(0, 0.0001, (12 * RATE, 2)), 0) for _ in range(2)
        )
        apart = as_it_is_heard(one, RATE) + as_it_is_heard(other, RATE)
        self.assertLess(
            float(np.abs(as_it_is_heard(one + other, RATE) - apart).max()),
            3 * 2.0 ** (-23),
        )

    def test_it_never_takes_more_at_a_seam_than_beside_it(self):
        masks = 0.05 * torch.ones(1, 1, 2, BINS, 6, dtype=torch.complex64)
        seam = BINS // 4
        masks[..., seam : seam + 20, :] = 1
        masks[..., seam + 200 : seam + 204, :] = 1
        mended = over_the_seams(masks.requires_grad_(), 4)
        self.assertLess(float(mended[..., seam - 10 : seam + 40, :].abs().max()), 0.051)
        self.assertTrue(
            torch.equal(
                mended[..., seam + 100 : seam + 300, :],
                masks[..., seam + 100 : seam + 300, :],
            )
        )
        mended.abs().sum().backward()
        self.assertTrue(bool(masks.grad.abs().isfinite().all()))

    def test_the_dear_cells_lie_between_the_partials_of_loud_singing_only(self):
        at, draw = (torch.arange(6 * RATE) / RATE, torch.Generator().manual_seed(4))
        tone = sum(0.1 / n * torch.sin(2 * np.pi * 300 * n * at) for n in range(1, 9))
        hiss = 0.1 * torch.randn(len(at), generator=draw)
        voice = (tone * ((at > 1) & (at < 3)) + hiss * ((at > 4) & (at < 5)))[
            None
        ].expand(2, -1)
        noise = 0.001 * torch.randn(2, len(at), generator=draw)
        sung = sung_loud(voice)
        seconds = torch.arange(len(sung)) * 1024 / RATE
        self.assertTrue(bool((sung[(seconds > 1.3) & (seconds < 2.7)] == 1).all()))
        self.assertEqual(float(sung[(seconds < 1) | (seconds > 3)].max()), 0)
        there = near_the_noise(
            squeezed(voice[None], 4096), squeezed(noise[None], 4096), sung[None], 4096
        )[0, 0]
        hertz, frames = (
            torch.fft.rfftfreq(4096, 1 / RATE),
            torch.arange(there.shape[-1]) * 1024 / RATE,
        )
        inside, partial = (
            (frames > 1.4) & (frames < 2.6),
            ((hertz / 300 - (hertz / 300).round()).abs() * 300 < 20)
            & (hertz > 200)
            & (hertz < 2500),
        )
        middle = (
            ((hertz / 300 - (hertz / 300).round()).abs() * 300 > 120)
            & (hertz > 200)
            & (hertz < 2000)
        )
        self.assertEqual(float(there[partial][:, inside].float().max()), 0)
        self.assertGreater(float(there[middle][:, inside].float().mean()), 0.8)
        self.assertEqual(float(there[(hertz < 299) | (hertz > 2401)].float().max()), 0)
        low = sum(0.1 / n * torch.sin(2 * np.pi * 110 * n * at) for n in range(1, 24))[
            None
        ].expand(2, -1)
        under_a_man = near_the_noise(
            squeezed(low[None], 4096),
            squeezed(noise[None], 4096),
            sung_loud(low)[None],
            4096,
        )[0, 0]
        self.assertGreater(
            float(under_a_man[(hertz > 300) & (hertz < 900)][:, inside].float().mean()),
            0.05,
        )
        self.assertEqual(
            float(there[:, (frames < 0.9) | (frames > 3.1)].float().max()), 0
        )

    def test_noise_left_there_costs_more_and_nothing_changes_without_the_price(self):
        at, draw = (torch.arange(3 * RATE) / RATE, torch.Generator().manual_seed(5))
        voice = sum(0.1 / n * torch.sin(2 * np.pi * 300 * n * at) for n in range(1, 9))[
            None, None
        ].expand(1, 2, -1)
        noise = 0.001 * torch.randn(1, 2, len(at), generator=draw)
        sung = sung_loud(voice[0])[None]

        def cost(share, **more):
            return float(
                backward(
                    (noise * share).clone().requires_grad_(),
                    voice + noise,
                    noise,
                    0.0,
                    **more,
                ).sum()
            )

        self.assertEqual(cost(0.5), cost(0.5, sung=sung, dear=0.0))
        self.assertGreater(cost(0.5, sung=sung, dear=12.0), 1.2 * cost(0.5))
        self.assertAlmostEqual(
            cost(1.5, sung=sung, dear=12.0), cost(1.5), delta=0.35 * cost(1.5)
        )
        self.assertEqual(cost(0.5, sung=0 * sung, dear=12.0), cost(0.5))

    def test_by_level_the_right_loudness_costs_least_under_a_voice(self):
        at, draw = (torch.arange(3 * RATE) / RATE, torch.Generator().manual_seed(6))
        voice = 0.1 * torch.randn(1, 2, len(at), generator=draw)
        noise, other = (
            0.001 * torch.randn(1, 2, len(at), generator=draw) for _ in range(2)
        )

        def cost(taken):
            return float(errors_by_level(taken, noise, voice, 2048, 2.0))

        right = cost(other)
        self.assertLess(right, 0.4 * cost(0 * other))
        self.assertLess(right, cost(0.5 * other))
        self.assertLess(right, cost(2 * other))
        tone = other + 0.02 * torch.sin(2 * np.pi * 440 * at)
        self.assertGreater(cost(tone), 1.01 * right)

    def test_by_level_a_noise_alone_is_asked_cell_by_cell(self):
        draw = torch.Generator().manual_seed(7)
        noise, other = (
            0.01 * torch.randn(1, 2, 2 * RATE, generator=draw) for _ in range(2)
        )

        def cost(taken):
            return float(errors_by_level(taken, noise, 0 * noise, 2048, 0.0))

        self.assertGreater(cost(other), 20 * cost(noise))

    def test_a_run_waits_for_the_floor_of_every_example_and_draws_the_same_again(self):
        plan, seen = (NoisePlan(4, 2, 3, 0.001, 1, 5, 100, shape=SMALL), [])
        for _ in range(2):
            with tempfile.TemporaryDirectory() as folder:
                run, examples = (
                    NoiseRun(Path(folder), plan, CPU, 0),
                    laid(measured=0.7),
                )
                seen.append([run.fill(examples, step) for step in range(5)])
                for parts, floor, known, *_ in run.slots:
                    self.assertEqual(floor.shape, (len(known), BINS + 1))
                    self.assertTrue(float(known.min()) >= 0 and float(known.max()) <= 1)
                    self.assertGreaterEqual(len(known), parts.shape[-1] // RATE)
        self.assertEqual(seen[0], seen[1])


if __name__ == "__main__":
    unittest.main()
