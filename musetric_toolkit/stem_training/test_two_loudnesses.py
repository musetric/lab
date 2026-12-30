# ruff: noqa: PLR2004
from __future__ import annotations

import unittest

import torch

from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import (
    NEVER_UNDER,
    NOISE,
    SOUND,
    Truth,
    TwoLoudnesses,
    TwoLoudnessesConfig,
    loudness_costs,
    octave_of,
    quietest,
)

SMALL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "song_width": 16,
    "song_heads": 2,
    "song_depth": 1,
    "frames": 48,
}
ALL = float(RATE)


def model(**changed) -> TwoLoudnesses:
    torch.manual_seed(1)
    return TwoLoudnesses(TwoLoudnessesConfig(**SMALL, **changed))


def truth_of(
    noise: torch.Tensor, counted: float = 1.0, limit: float = 1e-06, top_hz: float = ALL
) -> Truth:
    frames = SMALL["frames"] if noise.shape[-1] > 8 else noise.shape[-1]
    return Truth(
        noise,
        torch.full((len(noise), 10, frames), counted),
        torch.full((len(noise), 10, frames), limit),
        torch.full((len(noise),), top_hz),
    )


def example(taught: TwoLoudnesses, seed: int = 1, seconds: int = 3) -> tuple:
    draw = torch.Generator().manual_seed(seed)
    time = torch.arange(seconds * RATE) / RATE
    sound = (
        sum(torch.sin(2 * torch.pi * 220 * part * time) / part for part in range(1, 12))
        * (time % 1 < 0.6)
        * 0.5
    )
    noise, sound = (
        0.02 * torch.randn(2, len(time), generator=draw),
        sound.expand(2, -1),
    )
    window = taught.config.window
    starts = [0, 20000, 60000]

    def cut(wave):
        return torch.stack([wave[:, start : start + window] for start in starts])

    mixed = sound + noise
    quiet, levels = (quietest(taught.power_of(mixed)), taught.song_levels(mixed))
    return (
        cut(mixed),
        levels.expand(3, *levels.shape),
        torch.tensor(starts, dtype=torch.float32),
        quiet.expand(3, -1),
        cut(noise),
    )


class Told(unittest.TestCase):

    def test_the_noise_begins_at_the_quietest_cells_and_the_sound_at_the_mixture(self):
        taught = model()
        windows, levels, start, quiet, _ = example(taught)
        told = taught.told(windows, levels, start, quiet)
        self.assertTrue(
            torch.allclose(
                told[:, NOISE] / quiet[:, :, None],
                torch.tensor(1 + NEVER_UNDER),
                rtol=0.001,
            )
        )
        self.assertTrue(
            torch.allclose(
                told[:, SOUND] / (taught.power_of(windows) + quiet[:, :, None]),
                torch.tensor(1.0),
                rtol=0.002,
            )
        )

    def test_with_every_second_band_turned_over_its_floor_is_turned_over_too(self):
        plain, turned = (model(), model(turned=True))
        windows, levels, start, quiet, _ = example(plain)
        spectrum = plain.spectrum(windows)
        given, other = (
            one.told_of_floor(spectrum, quiet, torch.ones(3)) for one in (plain, turned)
        )
        bands = [part.chunk(4, 1) for part in (given, other)]
        for at, (one, two) in enumerate(zip(*bands, strict=False)):
            torch.testing.assert_close(two, one.flip(2) if at % 2 else one)
        told = turned.told(windows, levels, start, quiet)
        self.assertTrue(
            torch.allclose(
                told[:, NOISE] / quiet[:, :, None],
                torch.tensor(1 + NEVER_UNDER),
                rtol=0.001,
            )
        )

    def test_it_never_falls_thirty_decibels_under_the_quietest_cells(self):
        taught = model()
        with torch.no_grad():
            taught.head[-1].bias.fill_(-30.0)
        windows, levels, start, quiet, _ = example(taught)
        told = taught.told(windows, levels, start, quiet).detach()
        self.assertGreaterEqual(
            float((told / quiet[:, None, :, None]).min()), NEVER_UNDER * 0.999
        )

    def test_the_quietest_cells_of_a_noise_lie_a_little_under_its_mean(self):
        taught, draw = (model(), torch.Generator().manual_seed(3))
        noise = 0.01 * torch.randn(1, 20 * RATE, generator=draw)
        for sides in (
            noise.expand(2, -1),
            0.01 * torch.randn(2, 20 * RATE, generator=draw),
        ):
            off = 10 * torch.log10(quietest(taught.power_of(sides))[100:] / 0.0001)
            self.assertLess(float(off.max()), 0.5)
            self.assertGreater(float(off.median()), -3.5)

    def test_silence_does_not_make_the_quietest_cells(self):
        taught, draw = (model(), torch.Generator().manual_seed(3))
        noise = 0.01 * torch.randn(1, 20 * RATE, generator=draw).expand(2, -1).clone()
        whole = quietest(taught.power_of(noise))
        noise[:, 5 * RATE : 15 * RATE] = 0
        self.assertLess(
            float(
                (10 * torch.log10(quietest(taught.power_of(noise)) / whole)[100:])
                .abs()
                .median()
            ),
            1.0,
        )
        self.assertTrue(
            torch.isfinite(quietest(taught.power_of(torch.zeros(2, RATE)))).all()
        )

    def test_a_gate_that_shuts_makes_no_quietest_cells_however_loud_the_file_is(self):
        taught, draw = (model(), torch.Generator().manual_seed(3))
        noise = 0.01 * torch.randn(1, 20 * RATE, generator=draw).expand(2, -1).clone()
        whole = quietest(taught.power_of(noise))
        noise[:, 5 * RATE : 15 * RATE] *= 10 ** (-90 / 20)
        for louder in (1.0, 0.01, 100.0):
            off = (
                10
                * torch.log10(
                    quietest(taught.power_of(noise * louder)) / louder**2 / whole
                )[100:]
            )
            self.assertLess(float(off.abs().median()), 1.0)


class Costs(unittest.TestCase):

    def setUp(self):
        draw = torch.Generator().manual_seed(2)
        self.quiet = torch.full((1, 2049), 0.0001)
        self.true = 0.001 * torch.empty(1, 2, 2049, 400).exponential_(generator=draw)

    def cost(self, told: torch.Tensor, truth: Truth) -> torch.Tensor:
        return loudness_costs(told, self.true, self.quiet, truth, 4096)[0]

    def test_the_mean_loudness_costs_least(self):
        truth, at = (
            truth_of(torch.zeros(1, 2, 1)),
            lambda db: self.cost(
                torch.full_like(self.true, 0.001 * 10 ** (db / 10)), truth
            ),
        )
        for part, dearer, far in ((NOISE, 0.31, 60), (SOUND, 0.31, 900)):
            self.assertEqual(
                min(range(-30, 31, 3), key=lambda db: float(at(db)[part])), 0
            )
            self.assertAlmostEqual(float(at(3)[part] - at(0)[part]), 0.19, delta=0.03)
            self.assertAlmostEqual(
                float(at(-3)[part] - at(0)[part]), dearer, delta=0.03
            )
            self.assertGreater(float(at(-30)[part]), far)

    def test_an_example_that_is_told_far_too_soft_does_not_drown_the_others(self):
        truth, pulls = (truth_of(torch.zeros(1, 2, 1)), [])
        for db in (-10, -30, -90):
            told = (
                torch.full_like(self.true, 0.001 * 10 ** (db / 10))
                .log()
                .requires_grad_()
            )
            self.cost(told.exp(), truth)[NOISE].backward()
            pulls.append(float(told.grad.norm()))
        self.assertLess(pulls[0], pulls[1])
        self.assertLess(pulls[2], 3 * pulls[0])

    def test_where_nothing_is_counted_only_more_than_the_limit_costs(self):
        truth = truth_of(torch.zeros(1, 2, 1), counted=0.0, limit=0.01)
        self.assertEqual(
            self.cost(torch.full_like(self.true, 0.009), truth).tolist(), [0.0, 0.0]
        )
        over = self.cost(torch.full_like(self.true, 0.1), truth)
        self.assertAlmostEqual(float(over[NOISE]), 2.303, places=2)
        self.assertEqual(float(over[SOUND]), 0.0)

    def test_an_octave_counts_by_itself_and_nothing_counts_over_the_top(self):
        truth = truth_of(torch.zeros(1, 2, 1), counted=0.0, limit=1.0, top_hz=5000.0)
        truth.counted[0, 4] = 1
        hertz = torch.arange(2049) * RATE / 4096
        told = torch.full_like(self.true, 0.001)
        base = self.cost(told, truth)
        for where, costs in (
            (octave_of(hertz) == 4, True),
            (octave_of(hertz) == 3, False),
            (hertz > 5000, False),
        ):
            wrong = told.clone()
            wrong[:, :, where] = 1e-05
            self.assertEqual(bool((self.cost(wrong, truth) > base + 1).all()), costs)

    def test_a_moment_that_is_not_known_is_asked_nothing(self):
        truth, told = (
            truth_of(torch.zeros(1, 2, 1)),
            torch.full_like(self.true, 0.001),
        )
        truth = Truth(
            truth.noise,
            truth.counted.repeat(1, 1, 400),
            truth.limit.repeat(1, 1, 400),
            truth.top_hz,
        )
        whole = self.cost(told, truth)
        truth.counted[..., 100:300], truth.limit[..., 100:300] = (0, torch.inf)
        told[..., 100:300] = 1.0
        self.assertTrue(torch.allclose(self.cost(told, truth), whole, atol=0.03))
        truth.limit[...], truth.counted[...] = (torch.inf, 0)
        self.assertEqual(self.cost(told, truth).tolist(), [0.0, 0.0])

    def test_silence_costs_nothing(self):
        truth, told = (
            truth_of(torch.zeros(1, 2, 1)),
            torch.full_like(self.true, 0.001),
        )
        whole = self.cost(told, truth)
        self.true[..., 200:] = 0
        told[..., 200:] = 1.0
        self.assertTrue(torch.allclose(self.cost(told, truth), whole, atol=0.03))


if __name__ == "__main__":
    unittest.main()
