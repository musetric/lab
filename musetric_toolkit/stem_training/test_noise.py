# ruff: noqa: PLR2004
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import torch

from musetric_toolkit.stem_training import test_laid
from musetric_toolkit.stem_training.examples import Examples
from musetric_toolkit.stem_training.noises import MOMENT, end_to_end, repeated, thrown
from musetric_toolkit.stem_training.recorded_noises import at_rate
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    STEMS,
    SongUNet,
    SongUNetConfig,
)
from musetric_toolkit.stem_training.stem_loss import (
    backward,
    demand_parts,
    hold_back,
    noise_error,
    pulls_of,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.train import Plan, fields_of

setUpModule = use_catalog

SMALL = SongUNetConfig(
    width=16, heads=4, depth=1, song_width=32, song_heads=2, song_depth=1, voiceless=4
)
BAND = STEMS.index("instrumental")


class NoiseTests(unittest.TestCase):
    setUpClass, tearDownClass = (
        classmethod(test_laid.LaidTests.setUpClass.__func__),
        classmethod(test_laid.LaidTests.tearDownClass.__func__),
    )
    pinned, examples, drawn = (
        classmethod(test_laid.LaidTests.pinned.__func__),
        test_laid.LaidTests.examples,
        test_laid.LaidTests.drawn,
    )

    def with_recorded(self, noise: float = 1.0, **others) -> Examples:
        draw = torch.Generator().manual_seed(6)
        recorded = {
            "steady": [("fan", torch.randn(2, 4 * RATE, generator=draw))],
            "single": [("tap", torch.randn(2, RATE // 4, generator=draw))],
        }
        listed = others.pop("listed", {})
        return Examples(
            self.songs,
            self.root,
            replace(test_laid.CALM, noise=noise, **others),
            torch.device("cpu"),
            recorded=recorded,
            **listed,
        )

    def test_noise_is_band_and_the_voices_stay(self) -> None:
        plain, noisy = (self.examples(), self.with_recorded())
        places = set()
        for seed in range(8):
            before, after = (self.drawn(plain, seed), self.drawn(noisy, seed))
            self.assertEqual(after.notes["noise"]["kind"], "fan")
            self.assertTrue(torch.equal(before.stems[:BAND], after.stems[:BAND]))
            self.assertTrue(
                torch.allclose(
                    after.stems[BAND] - after.noise, before.stems[BAND], atol=1e-06
                )
            )
            self.assertIsNone(before.noise)
            level = 10 * float(
                torch.log10(
                    after.noise.square().mean() / before.stems.sum(0).square().mean()
                )
            )
            self.assertAlmostEqual(level, after.notes["noise"]["db"], delta=1.0)
            places.add(after.notes["noise"]["where"])
        self.assertEqual(places, {"all", "voice", "band"})

    def test_the_noise_a_lead_holds_leaves_it_and_is_noise(self) -> None:
        own = {
            "one": {
                "dry_lead": {
                    **{key: self.files[0][key] for key in ("file", "sha256")},
                    "of": self.songs[0]["stems"]["dry_lead"]["sha256"],
                }
            }
        }
        plain = self.examples()
        cleaned = self.with_recorded(1e-09, listed={"noises": own})
        for seed in range(4):
            before, after = (self.drawn(plain, seed), self.drawn(cleaned, seed))
            self.assertTrue(
                torch.allclose(before.stems.sum(0), after.stems.sum(0), atol=0.0001)
            )
            held = float(after.noise.square().mean()) > 1e-06
            self.assertEqual(held, before.song == "one")
            self.assertTrue(
                torch.allclose(
                    before.stems[0] - after.noise, after.stems[0], atol=0.0001
                )
            )

    def test_a_voice_with_a_noise_of_its_own_is_not_asked_and_gets_none(self) -> None:
        noisy = {
            "one": {"dry_lead": [], "double_harmony": ["the owner's word: hiss"]},
            "two": {"dry_lead": []},
        }
        told = self.with_recorded(leave_out=0.5, listed={"noisy": noisy})
        plain = self.examples(leave_out=0.5)
        seen = set()
        for seed in range(16):
            before, after = (self.drawn(plain, seed), self.drawn(told, seed))
            clean = "double_harmony" in after.notes["left_out"]
            self.assertEqual((after.asks_noise, "noise" in after.notes), (clean, clean))
            if not clean:
                self.assertTrue(torch.equal(before.stems, after.stems))
                self.assertEqual(float(after.noise.abs().max()), 0.0)
            seen.add((after.song, clean))
        self.assertEqual(len(seen), 4)
        self.assertRaises(
            ValueError, self.with_recorded, pairs=0.5, listed={"noisy": noisy}
        )

    def test_a_sound_shorter_than_a_moment_is_laid_too(self) -> None:
        wave = thrown(
            [torch.ones(2, MOMENT // 3)],
            20 * RATE,
            np.random.default_rng(1),
            torch.device("cpu"),
        )
        self.assertGreater(float(wave.abs().max()), 0.5)

    def test_single_sounds_come_and_go(self) -> None:
        draw = np.random.default_rng(3)
        for seed in range(12):
            tap = torch.randn(
                2, RATE // 4, generator=torch.Generator().manual_seed(seed)
            )
            power = (
                thrown([tap], 40 * RATE, draw, torch.device("cpu"))
                .square()
                .mean(0)
                .unfold(0, MOMENT, MOMENT)
                .mean(1)
            )
            self.assertLess(float((power > 0.01).float().mean()), 0.7)
            self.assertLess(float(power.max()), 6.0)
        self.assertEqual(
            self.drawn(self.with_recorded(noise_events=1.0), 0).notes["noise"]["kind"],
            "tap",
        )

    def test_a_fifth_mask_leaves_the_five_stems_as_they_are(self) -> None:
        torch.manual_seed(0)
        plain, cut = (SongUNet(SMALL), SongUNet(replace(SMALL, noise=True)))
        torch.nn.init.normal_(plain.head[-1].weight, std=0.1)
        state = plain.state_dict()
        per_band, voices = (4 * SMALL.bands * 5, 4 * SMALL.bands * 4)
        self.assertEqual(cut.head[-1].weight.shape[0], per_band)
        self.assertEqual(plain.head[-1].weight.shape[0], voices)
        of_voices = torch.arange(per_band).reshape(SMALL.bands, 5, 4)[:, :4].flatten()
        for name in ("head.3.weight", "head.3.bias"):
            whole = torch.randn_like(cut.state_dict()[name]) * 0.1
            whole[of_voices] = state[name]
            state[name] = whole
        cut.load_state_dict(state)
        song = torch.randn(2, 12 * RATE) * 0.1
        before, after = (plain.separate(song), cut.separate(song, noise=True))
        self.assertTrue(torch.allclose(before, after[: len(STEMS)], atol=1e-05))
        self.assertEqual(len(after), len(STEMS) + 1)
        self.assertGreater(float(after[-1].square().mean()), 0)

    def test_the_question_is_answered_by_the_truth_and_missed_by_silence(self) -> None:
        wanted = torch.randn(1, 5, 2, 2 * RATE) * 0.1
        noise = torch.randn(1, 2, 2 * RATE) * 0.003
        wanted[:, -1] += noise
        silent = torch.zeros_like(noise)
        asked = torch.ones(1)
        right, missed = (
            noise_error(noise, wanted[:, -1], noise, wanted, asked),
            noise_error(silent, wanted[:, -1], noise, wanted, asked),
        )
        self.assertLess(float(right), 0.001)
        self.assertGreater(float(missed), 0.1)
        self.assertLess(
            float(noise_error(silent, wanted[:, -1], silent, wanted, asked)), 0.001
        )
        self.assertGreater(
            float(noise_error(noise, wanted[:, -1], silent, wanted, asked)), 0.1
        )
        self.assertEqual(
            float(noise_error(silent, wanted[:, -1], noise, wanted, 0 * asked)), 0.0
        )

    def test_a_faint_noise_pulls_no_harder_than_it_may(self) -> None:
        torch.manual_seed(3)
        model = SongUNet(replace(SMALL, noise=True))
        with torch.no_grad():
            for weight in model.parameters():
                weight.add_(torch.randn_like(weight) * 0.02)
        wanted = torch.randn(2, 5, 2, model.config.window) * 0.1
        noise = torch.randn(2, 2, model.config.window) * 0.001
        wanted[:, -1] += noise
        levels = torch.stack([model.song_levels(stems.sum(0)) for stems in wanted])
        parts, weights, asked = (demand_parts(STEMS), torch.ones(2, 7), torch.ones(2))
        last = list(model.head[-1].parameters())

        def grads(most: float | None, faint: float = 1.0) -> list[torch.Tensor]:
            model.zero_grad()
            found = model(wanted.sum(1), levels, torch.zeros(2))

            def error(said, band):
                return faint * noise_error(said, band, noise, wanted, asked)

            if most is None:
                backward(
                    found, wanted, weights, parts, error(model.said_noise, found[:, -1])
                )
            else:
                _, pulls = pulls_of(model.said_noise, found[:, -1], error)
                backward(
                    found,
                    wanted,
                    weights,
                    parts,
                    held=(model.said_noise, pulls, model.before_masks, most),
                )
                hold_back(
                    [model.noise_rows(one.grad) for one in last],
                    [one.grad for one in model.parameters() if one.grad is not None],
                    most,
                )
            return [
                one.grad.clone() for one in model.parameters() if one.grad is not None
            ]

        def whole(several):
            return torch.cat([one.flatten() for one in several])

        alone, free, held, plain = (
            whole(grads(None, 0.0)),
            whole(grads(1000000000.0, 100.0)),
            whole(grads(0.5, 100.0)),
            whole(grads(None, 100.0)),
        )
        self.assertLess(float((free - plain).norm() / plain.norm()), 0.001)
        self.assertGreater(float((free - alone).norm()), 2 * float(alone.norm()))
        self.assertLess(float((held - alone).norm()), 1.2 * float(alone.norm()))
        self.assertGreater(float((held - alone).norm()), 0.1 * float(alone.norm()))
        self.assertTrue(
            torch.allclose(
                whole(grads(1000000000.0, 1e-06)),
                whole(grads(None, 1e-06)),
                rtol=0.001,
                atol=1e-06,
            )
        )

    def test_a_network_that_is_not_asked_for_noise_any_more_keeps_its_rows(
        self,
    ) -> None:
        asked = Plan(
            steps=1,
            songs=[],
            plain=False,
            width=16,
            heads=4,
            batch=1,
            pool=1,
            rate=0.0001,
            warmup=1,
            seed=1,
            kept_every=1,
            noise=1.0,
            shape={"voiceless": 4},
        )
        after = replace(asked, noise=0.0, shape={"voiceless": 4, "noise": True})
        self.assertEqual(fields_of(asked), fields_of(after))
        self.assertFalse(fields_of(replace(asked, noise=0.0))["noise"])
        torch.manual_seed(4)
        model = SongUNet(replace(SMALL, noise=True))
        with torch.no_grad():
            for weight in model.parameters():
                weight.add_(torch.randn_like(weight) * 0.02)
        wanted = torch.randn(1, 5, 2, model.config.window) * 0.1
        found = model(
            wanted.sum(1), model.song_levels(wanted[0].sum(0))[None], torch.zeros(1)
        )
        backward(found, wanted, torch.ones(1, 7), demand_parts(STEMS))
        last = model.head[-1].weight.grad
        self.assertEqual(float(model.noise_rows(last).abs().sum()), 0)
        self.assertGreater(float(last.abs().sum()), 0)

    def test_a_recorded_noise_goes_round_without_a_gap_at_its_own_pitch(self) -> None:
        time = torch.arange(3 * RATE) / RATE
        hum = torch.sin(2 * torch.pi * 60 * time).expand(2, -1)
        laid = repeated(hum, 10 * RATE, np.random.default_rng(1))
        level = laid.square().mean(0).unfold(0, RATE // 20, RATE // 20).mean(1).sqrt()
        self.assertEqual(laid.shape, (2, 10 * RATE))
        self.assertAlmostEqual(float(laid.square().mean()), 1.0, places=3)
        self.assertGreater(float(level.min()), 0.5)
        short = torch.sin(
            2 * torch.pi * 61.7 * torch.arange(int(1.13 * RATE)) / RATE
        ).expand(2, -1)
        for laid in (
            repeated(short, 10 * RATE, np.random.default_rng(1)),
            end_to_end([short, 0.5 * short[:, 700:], short[:, 300:]]),
        ):
            level = (
                laid.square().mean(0).unfold(0, RATE // 20, RATE // 20).mean(1).sqrt()
            )
            self.assertGreater(float(level.min() / level.median()), 0.9)
            self.assertLess(float(level.max() / level.median()), 1.1)
        slower = at_rate(np.sin(2 * np.pi * 60 * np.arange(96000) / 48000)[None], 48000)
        self.assertEqual(slower.shape, (1, 88200))
        self.assertLess(
            float(
                np.abs(
                    slower[0, 1000:-1000]
                    - np.sin(2 * np.pi * 60 * np.arange(88200) / RATE)[1000:-1000]
                ).max()
            ),
            0.02,
        )


if __name__ == "__main__":
    unittest.main()
