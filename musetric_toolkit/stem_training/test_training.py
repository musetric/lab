# ruff: noqa: PLR2004
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import tempfile
import types
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.check import group_of, singers_of
from musetric_toolkit.stem_training.doubles import held_by_others, jumps
from musetric_toolkit.stem_training.examples import (
    Examples,
    Recipe,
    chances,
    chances_of_bands,
    heard_band,
    level_beside,
    read_file,
    read_song,
    shares_by_count,
)
from musetric_toolkit.stem_training.false_voice import false_voice, lost_voice
from musetric_toolkit.stem_training.keys import pitch_classes
from musetric_toolkit.stem_training.separate import learned_songs
from musetric_toolkit.stem_training.shapes import built, kind_of
from musetric_toolkit.stem_training.song_unet import (
    HALVINGS,
    RATE,
    STEMS,
    SongUNet,
    SongUNetConfig,
    lowest_to_the_band,
)
from musetric_toolkit.stem_training.stem_loss import (
    DEMANDS,
    FLOOR,
    QUIET,
    RESOLUTIONS,
    backward,
    cell_errors,
    demand_errors,
    demand_parts,
    freely_ordered,
    highs_errors,
    sizes,
    spectra,
    together_error,
    waveform_errors,
    whose_error,
)
from musetric_toolkit.stem_training.synthetic_catalog import use_catalog
from musetric_toolkit.stem_training.train import (
    Plan,
    Pool,
    Run,
    new_model,
    only_of,
    share_of,
)

setUpModule = use_catalog

DEMANDS_AT = {name: at for at, name in enumerate(DEMANDS)}
SMALL = SongUNetConfig(
    width=16, heads=4, depth=1, song_width=32, song_heads=2, song_depth=1
)
ROFORMER = {
    "kind": "roformer",
    "width": 32,
    "heads": 2,
    "depth": 2,
    "narrow": 8,
    "song_width": 32,
    "song_heads": 2,
    "song_depth": 1,
}
STREAMED = replace(SMALL, streams=1, stream_width=16, upper=1)
SECONDS = 20
FREE = {"voices": [], "band": []}


def made_song(names: tuple[str, ...], seed: int) -> dict[str, torch.Tensor]:
    draw = np.random.default_rng(seed)
    return {
        name: torch.from_numpy(
            draw.integers(-3000, 3000, (2, SECONDS * RATE), dtype=np.int16)
        )
        for name in names
    }


def made_rooms() -> list[tuple[str, list[tuple[float, torch.Tensor]]]]:
    fall = 10 ** (-3 * torch.arange(2 * RATE) / (2 * RATE))
    return [
        (
            "hall",
            [
                (
                    2.0,
                    torch.randn(
                        1, 2 * RATE, generator=torch.Generator().manual_seed(place)
                    )
                    * fall,
                )
                for place in range(2)
            ],
        )
    ]


def made_examples(
    names: tuple[str, ...], song: dict, recipe: Recipe | None = None
) -> Examples:
    examples = Examples.__new__(Examples)
    rooms = [f"room {i}" for i in range(len(song.get("rooms", ())))]
    examples.songs, examples.recipe, examples.device = (
        [{**song, "stems": {name: {} for name in names}}],
        recipe or Recipe(),
        torch.device("cpu"),
    )
    examples.audio, examples.chances, examples.lenders = (
        [made_song((*names, *rooms), 0)],
        np.ones(1),
        [0],
    )
    (
        examples.intervals,
        examples.solos,
        examples.unsung,
        examples.away,
        examples.own,
        examples.rooms,
    ) = ([[]], [], [], [{}], {}, made_rooms())
    return examples


def singer_and_voices(singer: str, *names: str) -> dict:
    return {
        "singer": singer,
        "stems": {name: {"sounds": 60.0} for name in ("dry_lead", *names)},
    }


class SongUNetTests(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = SongUNet(SMALL)
        self.song = torch.randn(2, SECONDS * RATE) * 0.1

    def test_an_untrained_network_leaves_the_mixture_in_the_instrumental(self) -> None:
        stems = self.model.separate(self.song)
        self.assertEqual(tuple(stems.shape), (len(STEMS), 2, SECONDS * RATE))
        self.assertLess(float((stems[-1] - self.song).abs().max()), 0.0001)

    def test_the_stems_sum_to_the_song(self) -> None:
        torch.nn.init.normal_(self.model.head[-1].weight, std=0.1)
        stems = self.model.separate(self.song)
        self.assertGreater(float(stems[0].abs().max()), 0.001)
        self.assertLess(float((stems.sum(0) - self.song).abs().max()), 0.0001)

    def test_the_voices_get_nothing_of_the_lowest_bins_and_the_rest_stays(self) -> None:
        free, held = (SongUNet(SMALL), SongUNet(replace(SMALL, voiceless=4)))
        torch.nn.init.normal_(free.head[-1].weight)
        held.load_state_dict(free.state_dict())
        song = torch.randn(2, SMALL.window)
        rows = torch.randn(1, SMALL.fft + 2, SMALL.frames, 2)
        with torch.no_grad():
            said = [
                model.network(
                    rows, model.song(model.song_levels(song)[None]), torch.zeros(1)
                )[0]
                for model in (free, held)
            ]
        self.assertGreater(float(said[0][:, :, :8].abs().min(-1).values.max()), 0)
        self.assertEqual(float(said[1][:, :, :8].abs().max()), 0)
        torch.testing.assert_close(said[0][:, :, 8:], said[1][:, :, 8:])

    def test_the_truth_gives_the_band_what_the_rule_gives_it(self) -> None:
        at = torch.arange(SMALL.window) / RATE
        thump, sung = (
            torch.sin(2 * torch.pi * hertz * at).expand(2, -1) for hertz in (16, 110)
        )
        stems = torch.zeros(1, len(STEMS), 2, SMALL.window)
        stems[0, 0], stems[0, -1] = (thump + sung, 0.5 * sung)
        true = SongUNet(replace(SMALL, voiceless=4)).true_stems(stems)
        inside = slice(RATE, -RATE)
        self.assertLess(float((true[0, 0] - sung)[:, inside].abs().max()), 0.02)
        self.assertLess(
            float((true[0, -1] - 0.5 * sung - thump)[:, inside].abs().max()), 0.02
        )
        self.assertLess(float((true.sum(1) - stems.sum(1)).abs().max()), 1e-05)
        self.assertEqual(float(true[0, 1:-1].abs().max()), 0)
        self.assertIs(SongUNet(SMALL).true_stems(stems), stems)
        self.assertIs(lowest_to_the_band(stems, 0), stems)

    def test_a_network_with_a_stream_for_every_stem_keeps_the_sum(self) -> None:
        model = SongUNet(STREAMED)
        torch.nn.init.normal_(model.head[-1].weight, std=0.1)
        stems = model.separate(self.song)
        self.assertGreater(float(stems[0].abs().max()), 0.001)
        self.assertLess(float((stems.sum(0) - self.song).abs().max()), 0.0001)
        said = model.stems_and_sounding(
            self.song[None, :, : SMALL.window],
            model.song_levels(self.song)[None],
            torch.zeros(1),
        )[1]
        self.assertEqual(said.shape[2], len(STEMS) - 1)

    def test_the_bottom_says_whose_every_cell_is(self) -> None:
        stems = torch.zeros(1, 5, 2, 441 * 40)
        times = torch.arange(stems.shape[3]) / RATE
        stems[0, 0], stems[0, 4] = (
            torch.sin(2 * torch.pi * 700 * times),
            torch.sin(2 * torch.pi * 7000 * times),
        )
        asked = torch.ones(1, len(DEMANDS))
        said = torch.full((1, 5, 8, 5), -9.0)
        said[:, 0, :2], said[:, 4, 2:] = (9.0, 9.0)
        self.assertLess(float(whose_error(said, stems, asked, 1024, 441)), 0.1)
        self.assertGreater(
            float(whose_error(said.roll(2, 1), stems, asked, 1024, 441)), 3
        )
        asked = torch.tensor([[0.0, 0, 0, 0, 1, 0, 0]])
        self.assertLess(
            float(
                whose_error(
                    said.index_select(1, torch.tensor([3, 1, 2, 0, 4])),
                    stems,
                    asked,
                    1024,
                    441,
                )
            ),
            0.1,
        )
        asked = torch.tensor([[0.0, 0, 1, 1, 1, 1, 1]])
        self.assertLess(
            float(
                whose_error(
                    said.index_select(1, torch.tensor([1, 0, 2, 3, 4])),
                    stems,
                    asked,
                    1024,
                    441,
                )
            ),
            0.1,
        )
        self.assertGreater(
            float(
                whose_error(
                    said.index_select(1, torch.tensor([2, 1, 0, 3, 4])),
                    stems,
                    asked,
                    1024,
                    441,
                )
            ),
            3,
        )

    def test_the_bottom_says_which_cells_are_of_one_voice_whichever_it_is(self) -> None:
        times = torch.arange(441 * 40) / RATE
        stems = torch.zeros(1, 5, 2, len(times))
        stems[0, 0], stems[0, 2] = (
            torch.sin(2 * torch.pi * 700 * times),
            torch.sin(2 * torch.pi * 7000 * times),
        )
        swapped = stems.index_select(1, torch.tensor([2, 1, 0, 3, 4]))
        asked = torch.ones(1, len(DEMANDS))
        apart = torch.zeros(1, 4, 8, 5)
        apart[:, 0, :2], apart[:, 1, 2:] = (1.0, 1.0)
        same = torch.ones(1, 4, 8, 5)
        for sung in (stems, swapped):
            self.assertLess(float(together_error(apart, sung, asked, 1024, 441)), 0.05)
            self.assertGreater(float(together_error(same, sung, asked, 1024, 441)), 0.4)
        both = torch.tensor([[0.0, 0, 0, 0, 1, 0, 0]])
        self.assertEqual(float(together_error(same, stems, both, 1024, 441)), 0.0)
        alone = stems.index_fill(1, torch.tensor([2]), 0.0)
        self.assertLess(float(together_error(same, alone, asked, 1024, 441)), 0.001)

    def test_the_roformer_keeps_the_sum_too(self) -> None:
        model = built(ROFORMER)
        self.assertEqual(kind_of(model), "roformer")
        self.assertLess(
            float((model.separate(self.song)[-1] - self.song).abs().max()), 0.0001
        )
        for part in model.leave:
            torch.nn.init.normal_(part, std=0.1)
        stems = model.separate(self.song)
        self.assertGreater(float(stems[0].abs().max()), 0.001)
        self.assertLess(float((stems.sum(0) - self.song).abs().max()), 0.0001)

    def test_a_window_hears_the_rest_of_the_song(self) -> None:
        torch.nn.init.normal_(self.model.head[-1].weight, std=0.1)
        window = self.song[None, :, : SMALL.window]
        other = self.song.clone()
        other[:, SMALL.window + RATE :] *= 5
        with torch.no_grad():
            found = [
                self.model(window, self.model.song_levels(song)[None], torch.zeros(1))
                for song in (self.song, other)
            ]
        self.assertGreater(float((found[0] - found[1]).abs().max()), 1e-05)

    def test_what_is_computed_twice_changes_nothing_that_is_learned(self) -> None:
        window, levels = (
            self.song[None, :, : SMALL.window],
            self.model.song_levels(self.song)[None],
        )
        for config in (SMALL, replace(SMALL, exact_last=True)):
            grads = []
            for levels_twice in (0, 1, HALVINGS + 1):
                torch.manual_seed(0)
                model = SongUNet(config)
                torch.nn.init.normal_(model.head[-1].weight, std=0.1)
                model.spare_memory(levels_twice)
                model(window, levels, torch.zeros(1)).square().sum().backward()
                grads.append(
                    torch.cat(
                        [
                            p.grad.flatten()
                            for p in model.parameters()
                            if p.grad is not None
                        ]
                    )
                )
            self.assertGreater(float(grads[0].norm()), 0)
            for other in grads[1:]:
                self.assertLess(
                    float((other - grads[0]).norm() / grads[0].norm()), 1e-05
                )

    def test_a_gate_begins_open_to_the_bit_and_can_shut_a_voice(self) -> None:
        for config in (
            replace(SMALL, voiceless=4, noise=True),
            replace(SMALL, exact_last=True),
        ):
            model, gated = (SongUNet(config), SongUNet(replace(config, gate=True)))
            torch.nn.init.normal_(model.head[-1].weight, std=0.1)
            missing, unknown = gated.load_state_dict(model.state_dict(), strict=False)
            self.assertEqual(
                (missing, unknown),
                (
                    [
                        "gate.weight",
                        "gate.bias",
                    ],
                    [],
                ),
            )
            window, levels = (
                self.song[None, :, : SMALL.window],
                model.song_levels(self.song)[None],
            )
            with torch.no_grad():
                torch.testing.assert_close(
                    gated(window, levels, torch.zeros(1)),
                    model(window, levels, torch.zeros(1)),
                    rtol=0,
                    atol=0,
                )
                before, noise = (
                    gated(window, levels, torch.zeros(1)),
                    gated.said_noise,
                )
                gated.gate.bias.unflatten(0, (config.bands, model.masks, 2))[
                    :, 2
                ] = -40.0
                after = gated(window, levels, torch.zeros(1))
            self.assertGreater(float(before[0, 2].abs().max()), 0.001)
            self.assertLess(float(after[0, 2].abs().max()), 1e-06)
            torch.testing.assert_close(
                after[0, [0, 1, 3]], before[0, [0, 1, 3]], rtol=0, atol=0
            )
            if config.noise:
                torch.testing.assert_close(gated.said_noise, noise, rtol=0, atol=0)

    def test_blocks_over_time_begin_without_a_trace_and_then_hear_along_time_alone(
        self,
    ) -> None:
        more = {"over_time": (0, 1, 2), "over_time_by": (1.0, 8.0, 32.0)}
        model, longer = (SongUNet(SMALL), SongUNet(replace(SMALL, **more)))
        torch.nn.init.normal_(model.head[-1].weight, std=0.1)
        missing, unknown = longer.load_state_dict(model.state_dict(), strict=False)
        self.assertEqual(
            ({name.split(".")[0] for name in missing}, unknown), ({"over_time"}, [])
        )
        window, levels = (
            torch.randn(1, 2, SMALL.window),
            model.song_levels(self.song)[None],
        )
        self.assertTrue(
            torch.equal(
                longer(window, levels, torch.zeros(1)),
                model(window, levels, torch.zeros(1)),
            )
        )
        (longer.spare_memory(), model.spare_memory())
        found = longer(window, levels, torch.zeros(1))
        self.assertTrue(torch.equal(found, model(window, levels, torch.zeros(1))))
        found[:, 0].square().mean().backward()
        for block in (longer.over_time[1][0], *longer.over_time[2]):
            self.assertGreater(float(block.time.out.weight.grad.abs().max()), 0)
            self.assertGreater(float(block.after.body[-1].weight.grad.abs().max()), 0)
        block = SongUNet(replace(SMALL, **more)).over_time[1][0]
        torch.nn.init.normal_(block.time.out.weight)
        cells = torch.randn(1, 2 * SMALL.width, 6, 40)
        struck = cells.clone()
        struck[:, :, 2, 5] += 3
        with torch.no_grad():
            moved = (block(struck) - block(cells)).abs().amax((0, 1))
        self.assertGreater(float(moved[2].min()), 0)
        self.assertEqual(float(moved[[0, 1, 3, 4, 5]].max()), 0)

    def test_the_gate_learns_from_the_first_step(self) -> None:
        gated = SongUNet(replace(SMALL, gate=True))
        torch.nn.init.normal_(gated.head[-1].weight, std=0.1)
        gated(
            self.song[None, :, : SMALL.window],
            gated.song_levels(self.song)[None],
            torch.zeros(1),
        ).square().sum().backward()
        self.assertGreater(float(gated.gate.weight.grad.norm()), 0)

    def test_the_last_level_in_full_precision_takes_the_same_weights_and_rounds_less(
        self,
    ) -> None:
        torch.nn.init.normal_(self.model.head[-1].weight, std=0.1)
        exact = SongUNet(replace(SMALL, exact_last=True))
        exact.load_state_dict(self.model.state_dict())
        window, levels = (
            self.song[None, :, : SMALL.window],
            self.model.song_levels(self.song)[None],
        )
        with torch.no_grad():
            rounded, less = (
                model(window, levels, torch.zeros(1)) for model in (self.model, exact)
            )
            with mock.patch.object(
                torch, "autocast", lambda *_, **__: contextlib.nullcontext()
            ):
                true, same = (
                    model(window, levels, torch.zeros(1))
                    for model in (self.model, exact)
                )
        torch.testing.assert_close(true, same, rtol=0, atol=0)
        self.assertLess(
            float((less - true).norm()), 0.8 * float((rounded - true).norm())
        )


class PlanTests(unittest.TestCase):

    def test_a_seed_for_the_beginning_changes_the_weights_and_not_the_examples(
        self,
    ) -> None:
        shape = {
            name: getattr(SMALL, name)
            for name in ("depth", "song_width", "song_heads", "song_depth")
        }
        plan = Plan(
            10, [], False, SMALL.width, SMALL.heads, 2, 2, 0.001, 1, 1, 10, shape=shape
        )
        cpu = torch.device("cpu")
        first, same, other = (
            new_model(one, cpu).enter.weight
            for one in (plan, replace(plan, begin_seed=1), replace(plan, begin_seed=2))
        )
        self.assertTrue(torch.equal(first, same))
        self.assertFalse(torch.equal(first, other))

    def test_a_lent_band_is_silent_at_the_places_that_may_hold_a_voice(self) -> None:
        wave = torch.full((2, 10 * RATE), 3000, dtype=torch.int16)
        self.assertTrue(torch.equal(heard_band(wave, {}), wave))
        cut = heard_band(wave, {"from": 1, "to": 9, "silent": [[2.0, 3.0], [6.5, 7.0]]})
        self.assertEqual((cut.dtype, cut.shape[1]), (torch.int16, 8 * RATE))
        inside = torch.cat(
            (cut[:, 2 * RATE : 3 * RATE], cut[:, int(6.5 * RATE) : 7 * RATE]), 1
        )
        self.assertEqual(int(inside.abs().max()), 0)
        self.assertEqual(
            int((cut == 3000).all(0).sum()),
            8 * RATE - int(1.5 * RATE) - 4 * (RATE // 50) + 2,
        )


class StemLossTests(unittest.TestCase):

    def test_the_error_of_a_sum_of_stems_is_that_of_the_summed_sound(self) -> None:
        found, wanted = torch.randn(2, 2, len(STEMS), 2, RATE)
        errors = demand_errors(found, wanted, demand_parts(STEMS), 1024)
        for at, named in enumerate(DEMANDS.values()):

            def summed(waves: torch.Tensor, named: tuple = named) -> torch.Tensor:
                return waves[:, [STEMS.index(name) for name in named]].sum(
                    1, keepdim=True
                )

            alone = torch.cat(
                (summed(found), summed(wanted), wanted.sum(1, keepdim=True)), 1
            )
            wave, true, mixture = alone.unbind(1)
            size, whole = (sizes(spectra(true, 1024)), sizes(spectra(mixture, 1024)))
            wrong = sizes(spectra(wave - true, 1024))
            by_hand = (wrong / (size + FLOOR * whole + QUIET)).mean(-1)
            self.assertLess(float((errors[:, at] - by_hand).abs().max()), 0.0001, named)

    def test_the_truth_costs_nothing_and_a_demand_left_out_teaches_nothing(
        self,
    ) -> None:
        wanted = torch.randn(1, len(STEMS), 2, RATE)
        parts = demand_parts(STEMS)
        self.assertLess(float(demand_errors(wanted, wanted, parts, 1024).max()), 1e-05)
        found = (wanted + torch.randn_like(wanted)).requires_grad_()
        weights = torch.tensor([[float(name == "lead+fx") for name in DEMANDS]])
        backward(found, wanted, weights, parts)
        self.assertGreater(float(found.grad[:, :2].abs().sum()), 0)
        self.assertEqual(float(found.grad[:, 2:].abs().sum()), 0)

    def in_range(
        self, waves: torch.Tensor, lowest: float, highest: float
    ) -> torch.Tensor:
        spectrum = torch.fft.rfft(waves)
        hz = torch.fft.rfftfreq(waves.shape[-1], 1 / RATE)
        return torch.fft.irfft(
            spectrum * ((hz >= lowest) & (hz < highest)), waves.shape[-1]
        )

    def test_the_error_of_the_highs_is_that_of_the_voices_together_and_the_band_in_three_ranges(  # noqa: E501
        self,
    ) -> None:
        wanted, found = torch.randn(2, 2, len(STEMS), 2, RATE)
        for fft in RESOLUTIONS:
            by_hand = torch.zeros(2)
            for some in (slice(0, 4), slice(4, 5)):
                wrong, true, mixture = (
                    spectra(waves.sum(1), fft)
                    for waves in ((found - wanted)[:, some], wanted[:, some], wanted)
                )
                for lowest, highest in ((1000, 2000), (2000, 5000), (5000, 12000)):
                    rows = slice(
                        round(lowest * fft / RATE), round(highest * fft / RATE)
                    )
                    size = (
                        sizes(true[:, :, rows])
                        + 0.3 * sizes(mixture[:, :, rows])
                        + 0.003 * sizes(mixture)
                        + QUIET
                    )
                    by_hand += (sizes(wrong[:, :, rows]) / size).mean(-1) / 7
            torch.testing.assert_close(
                highs_errors(found, wanted, fft), by_hand, rtol=0.0001, atol=0
            )

    def test_a_voice_left_out_of_the_quiet_highs_costs_there_and_one_left_out_below_does_not(  # noqa: E501
        self,
    ) -> None:
        loud = torch.randn(1, len(STEMS), 2, 2 * RATE)
        wanted = self.in_range(loud, 0, 800) + 0.03 * self.in_range(loud, 800, RATE)
        costs = []
        for lowest, highest in ((100, 700), (2000, 5000), (5000, 12000), (13000, RATE)):
            found = wanted.clone()
            found[:, 0] -= self.in_range(wanted[:, 0], lowest, highest)
            costs.append(float(highs_errors(found, wanted, 4096)))
        self.assertGreater(min(costs[1:3]), 5 * max(costs[0], costs[3]))
        self.assertAlmostEqual(costs[1], costs[2], delta=0.2 * costs[1])

    def test_highs_in_which_nothing_sounds_do_not_run_away(self) -> None:
        wanted = self.in_range(torch.randn(1, len(STEMS), 2, RATE), 100, 700)
        shared = wanted.sum(1, keepdim=True).expand_as(wanted) / len(STEMS)
        nothing = torch.zeros_like(wanted)
        for stems, found in (
            (wanted, wanted),
            (wanted, shared),
            (wanted, wanted + 0.0001 * torch.randn_like(wanted)),
            (nothing, nothing),
        ):
            found = found.clone().requires_grad_()  # noqa: PLW2901
            errors = sum(highs_errors(found, stems, fft) for fft in RESOLUTIONS)
            errors.sum().backward()
            self.assertTrue(bool(torch.isfinite(found.grad).all()))
            self.assertLess(float(errors.detach().max()), 1)

    def test_the_highs_add_their_pull_where_the_band_is_known_and_change_nothing_without_weight(  # noqa: E501
        self,
    ) -> None:
        wanted, noise = torch.randn(2, 2, len(STEMS), 2, RATE)
        weights = torch.ones(2, len(DEMANDS))
        weights[1, list(DEMANDS).index("instrumental")] = 0
        found, errors = ([], [])
        for given in ({}, {"highs": 0.0}, {"highs": 1.0}):
            leaf = (wanted + noise).requires_grad_()
            errors.append(backward(leaf, wanted, weights, demand_parts(STEMS), **given))
            found.append(leaf.grad)
        self.assertTrue(torch.equal(found[0], found[1]))
        self.assertTrue(torch.equal(errors[0], errors[2]))
        leaf = (wanted + noise).requires_grad_()
        sum(highs_errors(leaf, wanted, fft)[0] for fft in RESOLUTIONS).div(
            len(RESOLUTIONS) * weights.sum()
        ).backward()
        torch.testing.assert_close(
            found[2] - found[0], leaf.grad, rtol=0.001, atol=1e-09
        )
        self.assertGreater(float(leaf.grad[0].abs().max()), 0)
        self.assertEqual(float((found[2] - found[0])[1].abs().max()), 0)

    def test_the_error_of_the_cells_counts_each_against_its_own_loudness_by_octaves_over_200_hz(  # noqa: E501
        self,
    ) -> None:
        wanted, found = torch.randn(2, 2, len(STEMS), 2, RATE)
        for fft in RESOLUTIONS:
            wrong, voices, band = (
                spectra(waves, fft)
                for waves in (
                    (found - wanted)[:, :4].sum(1),
                    wanted[:, :4].sum(1),
                    wanted[:, 4],
                )
            )
            first, last = (
                next(row for row in range(fft) if row * RATE / fft >= 200),
                round(3000 * fft / RATE),
            )
            loudest = torch.stack(
                [
                    (voices + band)[song, :, first : last + 1].abs().max()
                    for song in range(2)
                ]
            )[:, None, None, None]
            each = (
                wrong.abs() / (voices.abs() + band.abs() + 0.01 * loudest + QUIET)
            ).mean((1, 3))
            weights = torch.tensor(
                [
                    row >= first and 1 / (row * RATE / fft + 100)
                    for row in range(fft // 2 + 1)
                ]
            )
            by_hand = (each * weights).sum(1) / weights.sum()
            torch.testing.assert_close(
                cell_errors(found, wanted, fft), by_hand, rtol=0.0001, atol=0
            )

    def test_a_quiet_voice_left_out_costs_as_much_as_a_loud_one_until_it_nears_the_floor(  # noqa: E501
        self,
    ) -> None:
        voice, band = (
            self.in_range(torch.randn(2, 2 * RATE), 300, 900) for _ in range(2)
        )
        loud = self.in_range(torch.randn(2, 2 * RATE), 1200, 2400)
        costs, usual = ([], [])
        for down in (0, 20, 40, 60):
            wanted = torch.zeros(1, len(STEMS), 2, 2 * RATE)
            wanted[0, 0], wanted[0, 4] = (
                10 ** (-down / 20) * voice,
                10 ** (-down / 20) * band + loud,
            )
            found = wanted.clone()
            found[:, 4] += found[:, 0]
            found[:, 0] = 0
            costs.append(float(cell_errors(found, wanted, 4096)))
            usual.append(
                float(
                    demand_errors(found, wanted, demand_parts(STEMS), 4096)[
                        0, list(DEMANDS).index("instrumental")
                    ]
                )
            )
        self.assertGreater(costs[1], 0.6 * costs[0])
        self.assertLess(usual[1], 0.2 * usual[0])
        self.assertLess(costs[2], 0.6 * costs[1])
        self.assertLess(costs[3], 0.1 * costs[0])

    def test_cells_in_which_nothing_sounds_do_not_run_away(self) -> None:
        wanted = self.in_range(torch.randn(1, len(STEMS), 2, RATE), 300, 700)
        shared = wanted.sum(1, keepdim=True).expand_as(wanted) / len(STEMS)
        nothing = torch.zeros_like(wanted)
        for stems, found in (
            (wanted, wanted),
            (wanted, shared),
            (wanted, wanted + 0.0001 * torch.randn_like(wanted)),
            (nothing, nothing),
        ):
            found = found.clone().requires_grad_()  # noqa: PLW2901
            errors = sum(cell_errors(found, stems, fft) for fft in RESOLUTIONS)
            errors.sum().backward()
            self.assertTrue(bool(torch.isfinite(found.grad).all()))
            self.assertLess(float(errors.detach().max()), 3)

    def test_the_cells_pull_on_the_voices_alone_and_only_where_the_band_is_known(
        self,
    ) -> None:
        wanted, noise = torch.randn(2, 2, len(STEMS), 2, RATE)
        weights = torch.ones(2, len(DEMANDS))
        weights[1, list(DEMANDS).index("instrumental")] = 0
        pulls, errors = ([], [])
        for given in ({}, {"cells": 0.0}, {"cells": 1.0}):
            leaf = (wanted + noise).requires_grad_()
            errors.append(backward(leaf, wanted, weights, demand_parts(STEMS), **given))
            pulls.append(leaf.grad)
        self.assertTrue(torch.equal(pulls[0], pulls[1]))
        self.assertTrue(torch.equal(errors[0], errors[2]))
        more = pulls[2] - pulls[0]
        self.assertGreater(float(more[0, :4].abs().max()), 0)
        self.assertEqual(float(more[0, 4].abs().max()), 0)
        self.assertEqual(float(more[1].abs().max()), 0)

    def test_the_error_of_the_waveform_teaches_only_what_is_asked(self) -> None:
        wanted = torch.randn(1, len(STEMS), 2, RATE)
        parts = demand_parts(STEMS)
        self.assertLess(float(waveform_errors(wanted, wanted, parts).max()), 1e-06)
        weights = torch.tensor([[float(name == "instrumental") for name in DEMANDS]])
        grads = []
        for waveform in (0.0, 1.0):
            found = (wanted + 0.1).requires_grad_()
            backward(found, wanted, weights, parts, waveform=waveform)
            grads.append(found.grad)
        self.assertEqual(float(grads[1][:, :-1].abs().sum()), 0)
        self.assertGreater(float((grads[1] - grads[0])[:, -1].abs().sum()), 0)


class MeansTests(unittest.TestCase):

    def test_a_longer_mean_reaches_further_back_and_the_usual_one_stays(self) -> None:
        for step in (1, 500, 9000, 20000):
            self.assertEqual(share_of(step, 1000), max(0.001, 1 / (step / 10 + 1)))
        self.assertAlmostEqual(share_of(10000, 3000, 4), 1 / 2501)
        self.assertAlmostEqual(share_of(20000, 3000, 4), 1 / 3000)
        self.assertAlmostEqual(share_of(20000, 10000, 4), 1 / 5001)

    def test_more_means_are_kept_beside_and_go_on_after_a_stop(self) -> None:
        shape = {
            name: getattr(SMALL, name)
            for name in ("depth", "song_width", "song_heads", "song_depth")
        }
        plan = Plan(
            10,
            [],
            False,
            SMALL.width,
            SMALL.heads,
            2,
            2,
            0.001,
            1,
            1,
            10,
            shape=shape,
            means=[3000],
        )
        with tempfile.TemporaryDirectory() as folder:
            place = pathlib.Path(folder) / "one"
            place.mkdir()
            run = Run(place, plan, torch.device("cpu"))
            self.assertEqual(list(run.means), [3000])
            self.assertIsNot(
                run.means[3000]["enter.weight"], run.average["enter.weight"]
            )
            run.means[3000]["enter.weight"].zero_()
            self.assertGreater(float(run.average["enter.weight"].abs().sum()), 0)
            run.write("starts.jsonl", {"step": 0})
            run.keep()
            run.checkpoint()
            kept = torch.load(
                place / "one-mean-3000" / "weights-0000000.pt", weights_only=True
            )
            self.assertEqual(float(kept["weights"]["enter.weight"].abs().sum()), 0)
            self.assertTrue((place / "one-mean-3000" / "starts.jsonl").exists())
            again = Run(place, plan, torch.device("cpu"))
            self.assertEqual(float(again.means[3000]["enter.weight"].abs().sum()), 0)


class LossOfPowerTests(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = pathlib.Path(held.name)
        shape = {
            name: getattr(SMALL, name)
            for name in ("depth", "song_width", "song_heads", "song_depth")
        }
        self.plan = Plan(
            10, [], False, SMALL.width, SMALL.heads, 2, 2, 0.001, 1, 1, 10, shape=shape
        )

    def run_of_two_states(self) -> None:
        run = Run(self.folder, self.plan, torch.device("cpu"))
        for run.step in (3, 5):
            run.checkpoint()
        for step in range(7):
            run.write("examples.jsonl", {"step": step, "song": "one"})

    def steps(self) -> list[int]:
        return [
            json.loads(line)["step"]
            for line in (self.folder / "examples.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_a_state_is_whole_on_the_disk_before_it_takes_its_name(self) -> None:
        self.run_of_two_states()
        done, real = ([], os.replace)
        with (
            mock.patch("os.fsync", lambda number: done.append("flushed")),
            mock.patch(
                "os.replace",
                lambda old, new: (done.append(pathlib.Path(new).name), real(old, new)),
            ),
        ):
            Run(self.folder, self.plan, torch.device("cpu")).checkpoint()
        self.assertEqual(done[-3:], ["flushed", "previous.pt", "last.pt"])

    def test_a_broken_state_is_put_aside_and_the_one_before_it_goes_on(self) -> None:
        self.run_of_two_states()
        last = self.folder / "last.pt"
        whole = last.read_bytes()
        middle = len(whole) // 2
        for broken in (
            b"\0" * len(whole),
            whole[:middle] + b"\7" * 5000 + whole[middle + 5000 :],
        ):
            last.write_bytes(broken)
            with contextlib.redirect_stdout(io.StringIO()):
                run = Run(self.folder, self.plan, torch.device("cpu"))
            self.assertEqual(run.step, 3)
            self.assertEqual((self.folder / "last.broken").read_bytes(), broken)
            self.assertFalse(last.exists())

    def test_no_step_stands_twice_when_a_run_goes_on(self) -> None:
        self.run_of_two_states()
        with (self.folder / "examples.jsonl").open("ab") as file:
            file.write(b"\0" * 4121)
        written = (self.folder / "examples.jsonl").read_bytes()
        for _ in range(2):
            Run(self.folder, self.plan, torch.device("cpu"))
            self.assertEqual(self.steps(), [0, 1, 2, 3, 4])
            self.assertEqual((self.folder / "examples.before-5").read_bytes(), written)


class StepInPartsTests(unittest.TestCase):

    def plan(self, **more) -> Plan:
        shape = {
            name: getattr(SMALL, name)
            for name in ("depth", "song_width", "song_heads", "song_depth")
        }
        return Plan(
            10,
            [],
            False,
            SMALL.width,
            SMALL.heads,
            4,
            6,
            0.001,
            1,
            1,
            10,
            shape={**shape, "voiceless": 4, "noise": True},
            demands={"backing": 2.0},
            whose=0.3,
            together=1.0,
            waveform=0.1,
            **more,
        )

    def batch(self, model: SongUNet) -> tuple[torch.Tensor, ...]:
        made = torch.Generator().manual_seed(3)
        stems = 0.1 * torch.randn(4, len(STEMS), 2, SMALL.window, generator=made)
        stems *= torch.tensor(
            [
                [1, 0.3, 0.5, 0.2, 1],
                [1, 0, 0, 0, 2],
                [0.01, 0, 0, 0, 1],
                [0.5, 0, 1, 0, 0.1],
            ]
        )[..., None, None]
        stems[1, 0, :, SMALL.window // 3 :] = 0
        levels = torch.stack(
            [
                model.song_levels(torch.randn(2, SECONDS * RATE, generator=made))
                for _ in range(4)
            ]
        )
        asked = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.float32,
        )
        return (
            stems,
            levels,
            torch.arange(4) * 100000.0,
            asked * torch.tensor([[1.0], [1.7], [1.0], [0.6]]),
            torch.zeros(4, dtype=torch.bool),
            None,
        )

    def pulls(
        self, run: Run, batch: tuple, parts: list[list[int]]
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        kept = {}
        with (
            mock.patch.object(
                run.optimiser,
                "step",
                lambda: kept.update(
                    {
                        name: value.grad.clone()
                        for name, value in run.model.named_parameters()
                        if value.grad is not None
                    }
                ),
            ),
            mock.patch.object(
                torch.nn.utils, "clip_grad_norm_", lambda *_: torch.ones(())
            ),
            mock.patch.object(torch, "autocast", lambda *_: contextlib.nullcontext()),
        ):
            errors, asides, _ = run.update(*batch, parts)
        return (errors, asides, kept)

    def test_the_pulls_of_the_parts_sum_to_that_of_the_whole_batch(self) -> None:
        parts, told = (demand_parts(STEMS), {})
        with tempfile.TemporaryDirectory() as folder:
            for at_once in (None, 2, 3, 1):
                run = Run(
                    pathlib.Path(folder),
                    self.plan(),
                    torch.device("cpu"),
                    at_once=at_once,
                )
                draw = torch.Generator().manual_seed(5)
                torch.nn.init.normal_(
                    run.model.head[-1].weight, std=0.05, generator=draw
                )
                told[at_once] = self.pulls(run, self.batch(run.model), parts)
        errors, asides, whole = told.pop(None)
        self.assertEqual(set(asides), {"sounding", "whose", "together"})
        for at_once, (parted, beside, pull) in told.items():
            torch.testing.assert_close(parted, errors, rtol=0.0001, atol=1e-06)
            self.assertEqual(set(pull), set(whole))
            for name, aside in asides.items():
                self.assertAlmostEqual(
                    float(beside[name] / aside),
                    1,
                    delta=0.0001,
                    msg=f"{name}, {at_once} at once",
                )
            for name, one in whole.items():
                self.assertLess(
                    float((pull[name] - one).norm() / one.norm()),
                    0.001,
                    f"{name}, {at_once} at once",
                )

    def test_what_is_held_back_over_the_whole_batch_is_refused_in_parts(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for more in ({"noise": 1.0, "noise_most": 0.5}, {"recipe": {"pairs": 0.1}}):
                with self.assertRaises(SystemExit):
                    Run(
                        pathlib.Path(folder),
                        self.plan(**{"recipe": {}, **more}),
                        torch.device("cpu"),
                        at_once=2,
                    )


class OtherListTests(unittest.TestCase):

    def test_what_was_made_from_other_stems_than_those_of_the_list_is_left_out_and_named(  # noqa: E501
        self,
    ) -> None:
        def stems(**pins):
            return {stem: {"sha256": pin} for stem, pin in pins.items()}

        songs = [
            {
                "song": "one",
                "stems": stems(dry_lead="a", double_harmony="b", instrumental="c"),
            },
            {"song": "two", "stems": stems(voices="d", instrumental="e")},
        ]
        tuned = {
            "one": {"dry_lead": {"of": "a"}, "double_harmony": {"of": "x"}},
            "two": {"dry_lead": {"of": "f"}},
            "three": {"dry_lead": {"of": "g"}},
        }
        moved = {
            "solos": [1],
            "voices": {"one": {"dry_lead": {"of": "a"}}},
            "bands": {"one": {"of": "x"}, "two": {"of": "e"}},
        }
        passages = {
            "one": {
                "of": {"dry_lead": "a", "double_harmony": "b", "backing": "h"},
                "passages": {"double_harmony": [1], "backing": [2]},
            },
            "two": {"of": {"dry_lead": "f"}, "passages": {}},
        }
        tuned, moved, passages, left = only_of(songs, tuned, moved, passages)
        self.assertEqual(
            tuned, {"one": {"dry_lead": {"of": "a"}}, "two": {}, "three": {}}
        )
        self.assertEqual((moved["solos"], list(moved["bands"])), ([1], ["two"]))
        self.assertEqual(
            passages,
            {
                "one": {
                    "of": {"dry_lead": "a", "double_harmony": "b"},
                    "passages": {"double_harmony": [1]},
                }
            },
        )
        self.assertEqual(
            left,
            ["one backing", "one double_harmony", "one instrumental", "two dry_lead"],
        )


class ExamplesTests(unittest.TestCase):

    def test_the_same_draw_makes_the_same_example(self) -> None:
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"), {"song": "made", "dry": True}
        )
        first, second = (examples.draw(np.random.default_rng(5)) for _ in range(2))
        self.assertTrue(torch.equal(first.stems, second.stems))
        self.assertEqual(first.notes, second.notes)

    def test_a_place_not_to_be_used_is_silent_at_any_speed(self) -> None:
        examples = made_examples(
            ("voices", "instrumental"), {"song": "made", "skip": [["0:05", "0:10"]]}
        )
        for seed in range(4):
            example = examples.draw(np.random.default_rng(seed))
            loud = example.stems.abs().amax((0, 1))
            silent = torch.nonzero(
                loud[: int(15 / example.notes["speed"] * RATE)] == 0
            ).flatten()
            self.assertAlmostEqual(
                float(silent[0]) / RATE * example.notes["speed"], 5, delta=0.01
            )
            self.assertAlmostEqual(
                float(silent[-1]) / RATE * example.notes["speed"], 10, delta=0.01
            )

    def test_a_lead_that_may_hold_an_effect_is_asked_only_with_it(self) -> None:
        examples = made_examples(("dry_lead", "instrumental"), {"song": "made"})
        asked = dict(zip(DEMANDS, examples.plain(0).weights.tolist(), strict=False))
        self.assertEqual(
            (asked["lead"], asked["fx"], asked["lead+fx"]), (0.0, 0.0, 1.0)
        )

    def test_some_songs_stay_as_they_are_and_all_others_are_drawn_as_before(
        self,
    ) -> None:
        names = ("dry_lead", "instrumental")
        drawn, half = (
            made_examples(names, {"song": "made", "dry": True}, Recipe(unchanged=share))
            for share in (0.0, 0.5)
        )
        kept = 0
        for seed in range(24):
            before, after = (
                examples.draw(np.random.default_rng([11, 0, seed]))
                for examples in (drawn, half)
            )
            expected = drawn.plain(0) if after.notes.pop("unchanged", False) else before
            kept += expected is not before
            self.assertTrue(torch.equal(after.stems, expected.stems))
            self.assertTrue(torch.equal(after.weights, expected.weights))
            self.assertEqual(after.notes, expected.notes)
        self.assertGreater(kept, 6)
        self.assertLess(kept, 18)

    def test_a_song_without_a_band_is_never_left_as_it_is(self) -> None:
        examples = made_examples(
            ("dry_lead", "instrumental"),
            {"song": "made", "dry": True},
            Recipe(unchanged=1.0),
        )
        self.assertIn("unchanged", examples.draw(np.random.default_rng(3)).notes)
        examples.songs[0]["stems"] = {
            name: file
            for name, file in examples.songs[0]["stems"].items()
            if name != "instrumental"
        }
        self.assertNotIn("unchanged", examples.draw(np.random.default_rng(3)).notes)

    def test_voices_of_a_song_as_it_is_stand_elsewhere_and_nothing_else_changes(
        self,
    ) -> None:
        names = ("dry_lead", "fx", "backing", "instrumental")
        examples = made_examples(
            names,
            {"song": "made", "away": {"dry_lead": {"instrumental": [[2.0, 6.0]]}}},
        )
        middle = {
            name: wave[:1].expand(2, -1).clone()
            for name, wave in examples.audio[0].items()
            if name != "instrumental"
        }
        examples.audio[0] |= {**middle, "fx": middle["dry_lead"] // 2}
        lead, fx, backing, band = (STEMS.index(name) for name in names)
        still, seen, apart = (examples.plain(0), {}, slice(int(6.5 * RATE), None))
        for seed in range(24):
            same, moved = (
                examples.plain(0, np.random.default_rng(seed), chance)
                for chance in (0.0, 0.5)
            )
            self.assertTrue(torch.equal(same.stems, still.stems))
            self.assertEqual((same.notes, moved.stems.shape), ({}, still.stems.shape))
            self.assertTrue(torch.equal(moved.weights, still.weights))
            placed = moved.notes.get("placed", {})
            for name, stem in (("dry_lead", lead), ("backing", backing)):
                self.assertEqual(
                    name in placed,
                    not torch.equal(moved.stems[stem], still.stems[stem]),
                )
                loud = float(
                    moved.stems[stem].square().sum() / still.stems[stem].square().sum()
                )
                self.assertTrue(
                    (
                        1 <= loud < 1.6
                        if placed.get(name) == "coloured"
                        else abs(loud - 1) < 0.01
                    ),
                    (placed.get(name), loud),
                )
            self.assertLess(
                float((moved.stems[fx] - moved.stems[lead] / 2)[:, apart].abs().max()),
                0.001,
            )
            self.assertEqual(
                "dry_lead" in placed,
                not torch.equal(moved.stems[band], still.stems[band]),
            )
            self.assertLess(
                float((moved.stems[band] - still.stems[band])[:, apart].abs().max()),
                0.001,
            )
            for name, place in placed.items():
                seen.setdefault(name, []).append(place)
        self.assertTrue(
            all(
                5 < len(places) < 19 and len(set(places)) > 2
                for places in seen.values()
            ),
            seen,
        )

    def test_the_band_of_a_song_as_it_is_is_made_narrower_and_nothing_else_changes(
        self,
    ) -> None:
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"), {"song": "made", "dry": True}
        )
        still, narrow = (examples.plain(0).stems, 0)
        for seed in range(24):
            moved, both = (
                examples.plain(0, np.random.default_rng(seed), chance, 0.25)
                for chance in (0.0, 0.5)
            )
            self.assertTrue(torch.equal(moved.stems[:-1], still[:-1]))
            self.assertTrue(
                torch.allclose(moved.stems[-1].sum(0), still[-1].sum(0), atol=1e-06)
            )
            sides = [
                float((stems[-1][0] - stems[-1][1]).square().mean().sqrt())
                for stems in (moved.stems, still)
            ]
            self.assertAlmostEqual(
                sides[0] / sides[1], moved.notes.get("band_width", 1.0), places=4
            )
            narrow += "band_width" in moved.notes
            self.assertEqual(
                "band_width" in both.notes, not torch.equal(both.stems[-1], still[-1])
            )
        self.assertTrue(1 < narrow < 13, narrow)

    def test_moved_voices_leave_the_windows_where_they_were(self) -> None:
        plan = Plan(1, [], True, 8, 1, 4, 1, 0.0001, 1, 3, 1)
        model = types.SimpleNamespace(
            song_levels=lambda mixture: mixture.mean(),
            config=types.SimpleNamespace(window=4 * RATE),
        )
        examples = made_examples(
            ("dry_lead", "backing", "instrumental"),
            {"song": "made", "dry": True},
            Recipe(near={"backing": 1.0}),
        )
        examples.audio[0]["backing"][:, 3 * RATE :] = 0
        starts = []
        for placed in (0.0, 1.0):
            pool = Pool(examples, model, replace(plan, placed=placed))
            self.assertEqual(
                ["placed" in pool.fill(step) for step in range(4)], [placed > 0] * 4
            )
            starts.append([pool.batch(step)[2].tolist() for step in range(4)])
        self.assertEqual(*starts)

    def test_a_quiet_band_changes_nothing_but_the_band(self) -> None:
        song = {"song": "made", "dry": True}
        plain, quiet = (
            made_examples(
                ("dry_lead", "instrumental"), song, Recipe(quiet_band=share)
            ).draw(np.random.default_rng(3))
            for share in (0.0, 1.0)
        )
        self.assertTrue(torch.equal(plain.stems[:-1], quiet.stems[:-1]))
        self.assertLess(
            float(quiet.stems[-1].abs().max()), 0.6 * float(plain.stems[-1].abs().max())
        )
        self.assertGreater(float(quiet.stems[-1].abs().max()), 0)

    def test_a_quiet_double_is_lowered_and_nothing_else_changes(self) -> None:
        song, names = (
            {"song": "made", "dry": True},
            ("dry_lead", "double_harmony", "backing", "instrumental"),
        )
        still = Recipe(
            alone=0.0,
            leave_out=0.0,
            effect=0.0,
            tone_db=0.0,
            other_voices_db=(0.0, 0.0),
            placed=0.5,
        )
        before, after = (
            made_examples(names, song, replace(still, quiet_voices=share))
            for share in (0.0, 1.0)
        )
        after.audio[0]["backing"] = before.audio[0]["backing"] = (
            before.audio[0]["backing"] // 32
        )
        for seed in range(4):
            (first, _), (second, notes) = (
                (e.stems, e.notes)
                for e in (
                    examples.draw(np.random.default_rng(seed))
                    for examples in (before, after)
                )
            )
            self.assertTrue(torch.equal(first[[0, 1, 3, 4]], second[[0, 1, 3, 4]]))
            self.assertEqual(list(notes["quiet"]), ["double_harmony"])
            fell = 10 * float(
                torch.log10(second[2].square().sum() / first[2].square().sum())
            )
            self.assertAlmostEqual(fell, notes["quiet"]["double_harmony"], delta=0.1)
            self.assertTrue(-20.1 < fell < -5.9, fell)
        self.assertAlmostEqual(
            level_beside(torch.ones(2, 3 * RATE), 0.1 * torch.ones(2, 3 * RATE)),
            -20,
            places=3,
        )

    def test_the_high_end_is_turned_for_all_voices_alike_and_for_the_band_apart_and_no_louder(  # noqa: E501
        self,
    ) -> None:
        names, usual = (
            ("dry_lead", "backing", "instrumental"),
            Recipe(
                varispeed=0.0,
                leave_out=0.0,
                alone=0.0,
                effect=0.0,
                tone_db=0.0,
                placed=0.0,
                narrow_band=0.0,
                voices_db=0.0,
                other_voices_db=(0.0, 0.0),
                other_band=0.0,
            ),
        )
        plain, toned = (
            made_examples(
                names, {"song": "made", "dry": True}, replace(usual, toned=share)
            )
            for share in (0.0, 1.0)
        )
        heights = []
        for seed in range(6):
            before, after = (
                examples.draw(np.random.default_rng(seed))
                for examples in (plain, toned)
            )

            def loud(stems):
                return stems.square().sum()

            for part in (slice(0, 4), slice(4, 5)):
                self.assertAlmostEqual(
                    float(
                        loud(after.stems[part].sum(0)) / loud(before.stems[part].sum(0))
                    ),
                    1,
                    delta=0.01,
                )
            first, then = (
                torch.fft.rfft(example.stems[:, :, : 60 * RATE]).abs()
                for example in (before, after)
            )
            hertz, turned = (
                torch.fft.rfftfreq(before.stems[:, :, : 60 * RATE].shape[2], 1 / RATE),
                {},
            )

            def part(spectrum, stem, low, high, hertz=hertz):
                return spectrum[stem][:, (hertz >= low) & (hertz < high)].square().sum()

            for stem in (0, 3, 4):
                over, under = (
                    10
                    * float(torch.log10(part(then, stem, *at) / part(first, stem, *at)))
                    for at in ((18000, 20000), (100, 2000))
                )
                turned[stem] = over - under
            self.assertAlmostEqual(turned[0], turned[3], delta=0.1)
            self.assertAlmostEqual(
                turned[0], after.notes["toned"]["voices"][0], delta=0.2
            )
            self.assertAlmostEqual(
                turned[4], after.notes["toned"]["band"][0], delta=0.2
            )
            heights.append((turned[0], turned[4]))
        self.assertGreater(max((abs(voices - band) for voices, band in heights)), 5)

    def test_the_band_of_the_headphones_lies_faint_under_every_voice_and_is_the_same_each_time(  # noqa: E501
        self,
    ) -> None:
        names, half = (("dry_lead", "backing", "instrumental"), SECONDS * RATE // 2)
        plain, heard = (
            made_examples(
                names, {"song": "made", "dry": True}, Recipe(headphones=share)
            )
            for share in (0.0, 1.0)
        )
        for examples in (plain, heard):
            for name in names[:2]:
                examples.audio[0][name][:, half:] = 0
        before, after, again = (plain.stems(0), heard.stems(0), heard.stems(0))
        self.assertTrue(torch.equal(before["instrumental"], after["instrumental"]))
        copies = {
            name: (after[name] - before[name])[:, half + RATE :] for name in names[:2]
        }
        for name, copy in copies.items():
            self.assertTrue(torch.equal(after[name], again[name]))
            under = 20 * float(
                torch.log10(
                    copy.square().mean().sqrt()
                    / before[name][:, :half].square().mean().sqrt()
                )
            )
            self.assertTrue(-60.5 < under < -49.5, under)
            hertz, there, band = (
                torch.fft.rfftfreq(copy.shape[1], 1 / RATE),
                torch.fft.rfft(copy.mean(0)).abs(),
                torch.fft.rfft(before["instrumental"][:, half + RATE :].mean(0)).abs(),
            )
            low, high = (
                there[some].square().sum() / band[some].square().sum()
                for some in (
                    (hertz > 20) & (hertz < 60),
                    (hertz > 900) & (hertz < 1100),
                )
            )
            self.assertGreater(10 * float(torch.log10(high / low)), 12)
        self.assertGreater(
            float((copies["dry_lead"] - copies["backing"]).abs().max()), 0
        )

    def test_a_lent_band_is_moved_into_the_voices_key_and_nothing_else_is_drawn_otherwise(  # noqa: E501
        self,
    ) -> None:
        time = torch.arange(SECONDS * RATE) / RATE

        def chord(root):
            return (
                (
                    sum(
                        (
                            torch.sin(2 * torch.pi * root * 2 ** (note / 12) * time)
                            for note in (0, 4, 7, 12, 16)
                        )
                    )
                    * 3000
                )
                .round()
                .to(torch.int16)
                .expand(2, -1)
            )

        steps, made = ((0, 2, 6, -1, 5, -5, 4), {})
        for share in (0.0, 1.0):
            examples = made_examples(
                ("dry_lead", "instrumental"),
                {"dry": True},
                Recipe(
                    in_key=share,
                    other_band=1.0,
                    leave_out=0.0,
                    alone=0.0,
                    varispeed=0.0,
                    tone_db=0.0,
                    effect=0.0,
                    guests="made",
                    guest_bands=0.4,
                ),
            )
            examples.songs = [
                {**examples.songs[0], "song": f"song {step}"} for step in steps
            ]
            examples.audio = [
                {
                    "dry_lead": chord(261.63 * 2 ** (step / 12)),
                    "instrumental": chord(261.63 * 2 ** (step / 12)),
                }
                for step in steps
            ]
            examples.chances, examples.lenders, examples.lent = (
                np.ones(len(steps)) / len(steps),
                list(range(len(steps))),
                np.ones(len(steps)) / len(steps),
            )
            examples.guests, examples.solos = (
                [
                    (f"guest {step}", chord(261.63 * 2 ** (step / 12)))
                    for step in (1, 3, 7, 9)
                ],
                [],
            )
            examples.intervals = [[] for _ in steps]
            examples.near_in_key = examples.bands_in_key() if share else {}
            made[share] = [
                examples.draw(np.random.default_rng(seed)) for seed in range(30)
            ]
        turned_ones = 0
        for by_chance, in_key in zip(made[0.0], made[1.0], strict=False):
            self.assertEqual(by_chance.song, in_key.song)
            self.assertTrue(torch.equal(by_chance.stems[0], in_key.stems[0]))
            self.assertNotEqual(in_key.notes["band"], in_key.song)
            self.assertEqual(
                by_chance.notes["band"].split()[0], in_key.notes["band"].split()[0]
            )
            fit, turn = in_key.notes["in_key"]
            sung, played = (pitch_classes(in_key.stems[part], RATE) for part in (0, 4))
            self.assertAlmostEqual(float(sung @ played), fit, delta=0.12)
            turned_ones += turn != 0
        self.assertGreater(turned_ones, 5)

    def test_what_leaves_the_pauses_changes_the_truth_and_never_the_mixture(
        self,
    ) -> None:
        names, away = (
            ("dry_lead", "backing", "instrumental"),
            {
                "dry_lead": {"instrumental": [[2, 6], [8, 8.4]]},
                "backing": {
                    "dry_lead": [[1, 1.8]],
                    "instrumental": [[1.82, 4]],
                    "double_harmony": [[10, 12]],
                },
            },
        )
        left = 0
        for seed in range(40):
            before, after = (
                made_examples(
                    names,
                    song,
                    Recipe(placed=0.5, narrow_band=0.5, other_band=0.0, near={}),
                )
                for song in ({"song": "a"}, {"song": "a", "away": away})
            )
            old, new = (
                examples.draw(np.random.default_rng(seed))
                for examples in (before, after)
            )
            self.assertEqual(old.notes, new.notes)
            self.assertLess(
                float((old.stems.sum(0) - new.stems.sum(0)).abs().max()), 0.5 / 32767
            )
            inside = [
                slice(
                    int(start * RATE / old.notes["speed"]) + 2000,
                    int(end * RATE / old.notes["speed"]) - 2000,
                )
                for start, end in ((2, 6), (1, 1.8), (10, 12))
            ]
            if "alone" in old.notes or old.stems[0].abs().max() == 0:
                continue
            self.assertLess(
                float(new.stems[0][:, inside[0]].square().mean().sqrt()),
                0.05 * float(old.stems[0][:, inside[0]].square().mean().sqrt()),
            )
            if old.stems[3].abs().max() > 0 and "effect" not in old.notes:
                for place in inside[1:]:
                    self.assertLess(
                        float(new.stems[3][:, place].square().mean().sqrt()),
                        0.05 * float(old.stems[3][:, place].square().mean().sqrt()),
                    )
                self.assertLess(
                    float((new.stems[2] - old.stems[3])[:, inside[2]].square().mean()),
                    0.0001 * float(old.stems[3][:, inside[2]].square().mean()),
                )
                left += 1
            outside = slice(
                int(6.4 * RATE / old.notes["speed"]),
                int(7.9 * RATE / old.notes["speed"]),
            )
            self.assertLess(
                float((old.stems[0] - new.stems[0])[:, outside].square().mean().sqrt()),
                0.02 * float(old.stems[0][:, outside].square().mean().sqrt()),
            )
        self.assertGreater(left, 10)
        noise = made_song(("noise",), 5)["noise"] // 10
        after.songs[0]["away"], after.away = (
            {"dry_lead": {"instrumental": [[2, 6], {"file": "noise"}]}},
            [{"noise": noise}],
        )
        old, new = (
            examples.draw(np.random.default_rng(4)) for examples in (before, after)
        )
        self.assertLess(
            float((old.stems.sum(0) - new.stems.sum(0)).abs().max()), 0.5 / 32767
        )
        gone = old.stems[0] - new.stems[0]
        self.assertAlmostEqual(
            float(
                gone[:, 10 * RATE : 14 * RATE].square().mean()
                / old.stems[0][:, 10 * RATE : 14 * RATE].square().mean()
            ),
            0.01,
            delta=0.002,
        )
        whole, cleaned = (before.plain(0), after.plain(0))
        self.assertLess(
            float((whole.stems.sum(0) - cleaned.stems.sum(0)).abs().max()), 0.5 / 32767
        )
        self.assertEqual(float(cleaned.stems[0][:, 2 * RATE : 6 * RATE].abs().max()), 0)
        self.assertLess(
            float(
                (cleaned.stems[0] - (whole.stems[0] - noise / 32767))[:, 7 * RATE :]
                .abs()
                .max()
            ),
            1e-06,
        )

    def test_a_second_voice_goes_over_the_lead_for_a_passage_and_the_labels_stay(
        self,
    ) -> None:
        names = ("dry_lead", "double_harmony", "instrumental")
        quiet = {
            "other_voices_db": (0.0, 0.0),
            "tone_db": 0.0,
            "voices_db": 0.0,
            "varispeed": 0.0,
            "effect": 0.0,
            "leave_out": 0.0,
            "alone": 0.0,
        }
        examples = made_examples(
            names,
            {"song": "one"},
            Recipe(raised=1.0, raised_edge=(0.02, 0.02), **quiet),
        )
        examples.passages = [{"double_harmony": [{"at": [5.0, 9.0], "over_db": 0.0}]}]
        inside, outside, told = (
            slice(int(5.1 * RATE), int(8.9 * RATE)),
            slice(int(9.1 * RATE), int(19 * RATE)),
            set(),
        )
        for seed in range(40):
            example = examples.draw(np.random.default_rng(seed))
            raised, stems = (example.notes["raised"], example.stems)
            power = stems.square().mean(1)
            over = 10 * torch.log10(power[2, inside].sum() / power[0, inside].sum())
            self.assertAlmostEqual(
                float(over), raised["db"] * (-1 if raised["back"] else 1), delta=0.2
            )
            self.assertAlmostEqual(
                float(
                    10 * torch.log10(power[2, outside].sum() / power[0, outside].sum())
                ),
                0.0,
                delta=0.1,
            )
            start = examples.window_start(
                example, 11 * RATE, np.random.default_rng(seed)
            )
            self.assertTrue(start < 9 * RATE and start + 11 * RATE > 5 * RATE)
            told.add((raised["what"], raised["back"]))
        self.assertEqual(len(told), 4)

    def test_second_voices_may_come_louder_and_nothing_else_changes(self) -> None:
        names, over = (("dry_lead", "double_harmony", "backing", "instrumental"), {})
        usual, louder = (
            made_examples(
                names,
                {"song": "one"},
                Recipe(
                    louder=share,
                    alone=0.0,
                    leave_out=0.0,
                    tone_db=0.0,
                    placed=0.0,
                    varispeed=0.0,
                ),
            )
            for share in (0.0, 0.5)
        )
        lead, second = (
            louder.audio[0][name].float().square().mean()
            for name in ("dry_lead", "double_harmony")
        )
        usual.passages = louder.passages = [
            {
                "double_harmony": [
                    {
                        "at": [5.0, 9.0],
                        "over_db": float(10 * torch.log10(second / lead)),
                    }
                ]
            }
        ]
        for seed in range(60):
            first, second = (
                examples.draw(np.random.default_rng(seed))
                for examples in (usual, louder)
            )
            self.assertTrue(
                torch.equal(first.stems[[0, 1, 3, 4]], second.stems[[0, 1, 3, 4]])
            )
            self.assertTrue(torch.equal(first.weights, second.weights))
            if "louder" in second.notes:
                power = second.stems.square().mean((1, 2))
                over[seed] = float(10 * torch.log10(power[2] / (power[0] + power[1])))
            else:
                self.assertTrue(torch.equal(first.stems, second.stems))
        self.assertTrue(15 < len(over) < 45)
        self.assertTrue(
            -3.5 < min(over.values()) < -1.0 and 4.0 < max(over.values()) < 6.5, over
        )

    def test_a_lower_floor_makes_leaving_a_second_voice_out_dearer_and_nothing_else(
        self,
    ) -> None:
        parts = demand_parts(STEMS)
        wanted = torch.randn(1, 5, 2, RATE)
        wanted[:, 2] *= 0.1
        wanted[:, 3] = 0
        without, leaked = (wanted.clone(), wanted.clone())
        without[:, 2] = 0
        leaked[:, 3] = 0.1 * torch.randn(2, RATE)
        for fft in RESOLUTIONS:
            usual, lower = (
                [
                    demand_errors(found, wanted, parts, fft, *floor)[0]
                    for found in (without, leaked)
                ]
                for floor in ((), (0.1,))
            )
            self.assertTrue(
                torch.equal(
                    usual[0], demand_errors(without, wanted, parts, fft, FLOOR)[0]
                )
            )
            self.assertGreater(float(lower[0][2]), 1.5 * float(usual[0][2]))
            self.assertEqual(float(lower[1][3]), float(usual[1][3]))
            for usual_errors, lower_errors in zip(usual, lower, strict=False):
                self.assertTrue(
                    torch.equal(usual_errors[[0, 1, 4, 5]], lower_errors[[0, 1, 4, 5]])
                )

    def test_a_false_voice_is_counted_only_where_the_band_plays_alone(self) -> None:
        stems = torch.zeros(5, 2, 20 * RATE)
        stems[4, :, 2 * RATE :] = torch.randn(2, 18 * RATE)
        stems[0, :, : 10 * RATE] = torch.randn(2, 10 * RATE)
        found = stems.clone()
        found[0, :, 12 * RATE : 14 * RATE] = 0.5 * torch.randn(2, 2 * RATE)
        found[2, :, 15 * RATE : 16 * RATE] = 0.15 * torch.randn(2, RATE)
        found[3, :, 5 * RATE : 6 * RATE] = torch.randn(2, RATE)
        row = false_voice(stems, found)
        self.assertEqual((row["seconds"], row["at"]), (10, [12, 13]))
        self.assertEqual(
            [round(share, 3) for share in row["heard"].values()], [0.3, 0.2, 0.1]
        )
        self.assertAlmostEqual(row["loud"], 0.2)

    def test_a_washed_voice_keeps_its_loudness_and_leaves_the_rest_alone(self) -> None:
        names, usual = (
            ("dry_lead", "backing", "instrumental"),
            Recipe(other_band=0, leave_out=0, alone=0),
        )
        dry, wet = (
            made_examples(
                names,
                {"song": "made", "dry": True},
                replace(usual, washed=share, washed_db=(10.0, 10.0)),
            )
            for share in (0.0, 1.0)
        )
        for examples in (dry, wet):
            examples.audio[0]["backing"][:, 10 * RATE :] = 0
        for seed in range(4):
            first, second = (
                examples.draw(np.random.default_rng(seed)) for examples in (dry, wet)
            )
            self.assertTrue(
                torch.equal(first.stems[[0, 1, 2, 4]], second.stems[[0, 1, 2, 4]])
            )
            self.assertEqual(second.notes["washed"], {"backing": 10.0})
            before, after = (
                example.stems[3].square().mean().log10() * 10
                for example in (first, second)
            )
            self.assertLess(abs(float(before - after)), 1.5)
            late = int(10.5 * RATE / first.notes["speed"])
            self.assertGreater(
                float(second.stems[3, :, late : late + RATE // 4].abs().max()),
                10 * float(first.stems[3, :, late : late + RATE // 4].abs().max()),
            )

    def test_a_singer_is_known_by_either_of_the_names_a_learned_song_has(self) -> None:
        checked = [
            {"song": "one", "singer": "Her Name", "asked": []},
            {"song": "two", "singer": "Her Name", "asked": []},
            {"song": "three", "singer": "Him", "asked": []},
        ]
        for learned, group in (
            ({"one": {"singer": "one"}}, "known singer, one voice"),
            ({"four": {"singer": "Her Name"}}, "known singer, one voice"),
            ({"four": {"singer": "Him"}}, "new singer, one voice"),
        ):
            self.assertEqual(
                group_of(checked[1], learned, singers_of(learned, checked)), group
            )

    def test_weights_learned_from_the_songs_of_the_starts_before_their_step(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as made:
            folder = pathlib.Path(made)
            starts = [(0, [("a", 1), ("b", 1)]), (100, [("a", 2), ("c", 1)])]
            rows = [
                {
                    "step": step,
                    "songs": [{"song": name, "sha256": file} for name, file in songs],
                }
                for step, songs in starts
            ]
            (folder / "starts.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            for step, wanted in (
                (50, {"a": 1, "b": 1}),
                (100, {"a": 1, "b": 1}),
                (101, {"a": 2, "b": 1, "c": 1}),
            ):
                learned = learned_songs(folder / f"weights-{step:07d}.pt")
                self.assertEqual(
                    {name: song["sha256"] for name, song in learned.items()}, wanted
                )

    def test_a_place_where_nobody_sings_is_the_band_whole_and_its_window_stays_inside(
        self,
    ) -> None:
        names, window = (("dry_lead", "backing", "instrumental"), 5 * RATE)
        song = {"song": "made", "dry": True, "skip": [["0:00", "0:02"]]}
        usual = Recipe(effect=0, tone_db=0, leave_out=0, alone=0)
        for voiced in (0.0, 1.0):
            examples = made_examples(
                names, song, replace(usual, unsung=1.0, unsung_voiced=voiced)
            )
            examples.audio[0]["dry_lead"][:, 4 * RATE :] = 0
            examples.audio[0]["backing"][:] = 0
            whole = made_song(("whole",), 7)["whole"].repeat(1, 2)
            whole[:, : 20 * RATE] //= 4
            examples.unsung, examples.places = (
                [{"place": "p1", "start": 24.0, "end": 34.0}],
                [whole],
            )
            for seed in range(6):
                example = examples.draw(np.random.default_rng(seed))
                self.assertEqual(
                    (example.notes["unsung"], example.notes["voiced"]),
                    ("p1", bool(voiced)),
                )
                start = examples.window_start(
                    example, window, np.random.default_rng(seed)
                )
                speed = example.notes["speed"]
                self.assertTrue(
                    24 * RATE / speed <= start + 1
                    and start + window <= 34 * RATE / speed + 1
                )
                self.assertGreater(example.stems.shape[2], 35 * RATE)
                self.assertGreater(float(example.stems[4, :, :RATE].abs().max()), 0)
                inside = example.stems[
                    0, :, int(24 * RATE / speed) : int(34 * RATE / speed)
                ]
                self.assertEqual(float(inside.abs().max()) > 0, bool(voiced))
                asked = {
                    name
                    for name, weight in zip(
                        DEMANDS, example.weights.tolist(), strict=False
                    )
                    if weight
                }
                self.assertEqual(asked, set(DEMANDS) - {"lead+fx"})
        plain, asked = (
            made_examples(names, song, usual),
            made_examples(names, song, replace(usual, unsung=0.5)),
        )
        asked.unsung, asked.places = (
            [{"place": "p1", "start": 24.0, "end": 34.0}],
            [whole],
        )
        same = [
            torch.equal(
                *(
                    e.draw(np.random.default_rng(seed)).stems[4, :, :RATE]
                    for e in (plain, asked)
                )
            )
            for seed in range(12)
        ]
        self.assertIn(sum(same), range(3, 10))

    def test_a_voice_left_in_the_band_is_counted_as_lost(self) -> None:
        stems = torch.zeros(5, 2, 10 * RATE)
        stems[4], stems[0, :, : 8 * RATE] = (
            torch.randn(2, 10 * RATE),
            torch.randn(2, 8 * RATE),
        )
        found = stems.clone()
        found[0, :, : 2 * RATE], found[4, :, : 2 * RATE] = (
            0.2 * stems[0, :, : 2 * RATE],
            stems[4, :, : 2 * RATE] + 0.8 * stems[0, :, : 2 * RATE],
        )
        row = lost_voice(stems, found)
        self.assertEqual((row["sung"], row["mostly"]), (8, 2))
        self.assertAlmostEqual(row["lost"], 0.2, places=2)

    def test_a_double_that_changes_its_side_twice_makes_two_jumps(self) -> None:
        true = torch.randn(2, 4 * RATE)
        came = torch.zeros(5, 2, 4 * RATE)
        came[2] = true
        came[0, :, RATE : 2 * RATE], came[2, :, RATE : 2 * RATE] = (
            true[:, RATE : 2 * RATE],
            0,
        )
        came[:, :, 3 * RATE : 3 * RATE + RATE // 2] = (
            0.5 * true[:, 3 * RATE : 3 * RATE + RATE // 2]
        )
        share, _ = held_by_others(came, true, RATE // 2)
        self.assertEqual(
            [round(float(side), 1) for side in share],
            [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 1.0],
        )
        self.assertEqual(jumps(share), 2)

    def test_a_pair_counts_for_the_better_order_and_nothing_else_does(self) -> None:
        wanted = torch.randn(3, 5, 2, RATE)
        found = wanted.clone()
        found[1:, :2], found[1:, 2:4] = (wanted[1:, 2:4], wanted[1:, :2])
        ordered = freely_ordered(found, wanted, torch.tensor([True, True, False]))
        self.assertTrue(torch.equal(ordered[:2], found[:2]))
        self.assertTrue(torch.equal(ordered[2], wanted[2]))
        self.assertLess(float((ordered.sum(1) - wanted.sum(1)).abs().max()), 1e-05)

    def test_a_harmony_made_from_the_lead_goes_into_its_own_stem(self) -> None:
        song = {"song": "made", "dry": True}
        for share in (0.0, 1.0):
            examples = made_examples(
                ("dry_lead", "instrumental"), song, Recipe(intervals=share, alone=0.0)
            )
            examples.intervals = [
                [made_song(("voice",), seed)["voice"][:1] for seed in (7, 8, 9)]
            ]
            drawn = [examples.draw(np.random.default_rng(seed)) for seed in range(4)]
            sounds = [
                float(example.stems[STEMS.index("double_harmony")].abs().max()) > 0
                for example in drawn
            ]
            self.assertEqual(any(sounds), share > 0)
            self.assertEqual(
                {"intervals" in example.notes for example in drawn}, {share > 0}
            )
            leads = [example.stems[0].abs().sum(0) for example in drawn]
            if share == 0:
                alone = leads
        self.assertTrue(
            all(
                (
                    torch.equal(first, second)
                    for first, second in zip(alone, leads, strict=False)
                )
            )
        )

    def test_a_voice_stands_anywhere_and_stays_itself(self) -> None:
        song, kinds = ({"song": "made", "dry": True}, set())
        still, moving = (
            made_examples(
                ("dry_lead", "instrumental"),
                song,
                Recipe(placed=share, alone=0.0, effect=0.0),
            )
            for share in (0.0, 1.0)
        )
        for examples in (still, moving):
            examples.audio[0]["dry_lead"][1] = examples.audio[0]["dry_lead"][0]
        for seed in range(24):
            before, after = (
                examples.draw(np.random.default_rng(seed)).stems
                for examples in (still, moving)
            )
            kinds.add(
                moving.draw(np.random.default_rng(seed)).notes["placed"]["dry_lead"]
            )
            self.assertTrue(torch.equal(before[1:], after[1:]))
            self.assertLess(float((before[0, 0] - before[0, 1]).abs().max()), 1e-05)
            self.assertGreater(float((after[0, 0] - after[0, 1]).abs().max()), 0.0001)
            power = float(after[0].square().sum() / before[0].square().sum())
            self.assertTrue(0.9 < power < 1.8, power)
        self.assertEqual(kinds, {"turned", "aside", "coloured", "smeared", "late"})
        narrow = made_examples(
            ("dry_lead", "instrumental"),
            song,
            Recipe(narrow_band=1.0, alone=0.0, effect=0.0),
        )
        first, second = (
            examples.draw(np.random.default_rng(3)).stems
            for examples in (still, narrow)
        )
        self.assertLess(
            float((second[-1, 0] - second[-1, 1]).square().sum()),
            float((first[-1, 0] - first[-1, 1]).square().sum()),
        )
        self.assertLess(
            float((second[-1].sum(0) - first[-1].sum(0)).abs().max()), 0.0001
        )

    def test_a_voice_with_its_own_effect_gets_none_of_ours(self) -> None:
        examples = made_examples(
            ("dry_lead", "instrumental"), {"song": "made", "wet": True}
        )
        for seed in range(10):
            example = examples.draw(np.random.default_rng(seed))
            self.assertNotIn("effect", example.notes)
            self.assertEqual(float(example.weights[DEMANDS_AT["lead"]]), 0)

    def test_voices_in_a_heap_are_asked_only_against_the_instrumental(self) -> None:
        examples = made_examples(("voices", "instrumental"), {"song": "made"})
        asked = {
            name
            for name, weight in zip(
                DEMANDS, examples.plain(0).weights.tolist(), strict=False
            )
            if weight
        }
        self.assertEqual(asked, {"instrumental"})

    def test_a_true_room_is_drawn_beside_the_made_ones(self) -> None:
        examples = made_examples(
            ("dry_lead", "instrumental"),
            {"song": "made", "dry": True, "rooms": [{}, {"skip": [["0:05", "0:10"]]}]},
        )
        notes = [examples.draw(np.random.default_rng(seed)).notes for seed in range(40)]
        self.assertEqual({note.get("room") for note in notes}, {None, 0, 1})
        self.assertFalse(
            [note for note in notes if "room" in note and "effect" in note]
        )
        examples.songs[0].update(wet=True, dry=False)
        for seed in range(12):
            asked = dict(
                zip(
                    DEMANDS,
                    examples.draw(np.random.default_rng(seed)).weights.tolist(),
                    strict=False,
                )
            )
            self.assertEqual(
                (asked["lead+fx"], asked["lead"], asked["fx"]), (1.0, 0.0, 0.0)
            )
        self.assertTrue([note for note in notes if "effect" in note])

    def test_a_band_is_lent_by_the_root_of_its_makers_number(self) -> None:
        songs = (
            [{"song": f"b{i}", "band_by": "Bob"} for i in range(25)]
            + [{"song": f"o{i}", "band_by": f"other {i % 40}"} for i in range(80)]
            + [{"song": "alone"}]
        )
        lent = chances_of_bands(songs)
        self.assertAlmostEqual(float(lent.sum()), 1.0)
        roots = 25**0.5 + 40 * 2**0.5 + 1
        self.assertAlmostEqual(float(lent[:25].sum()), 25**0.5 / roots)
        self.assertAlmostEqual(float(lent[-1]), 1 / roots)
        examples = made_examples(
            ("instrumental",), {"song": "one"}, Recipe(bands_by_maker=True)
        )
        examples.lenders, examples.lent = (list(range(len(songs))), lent)
        drawn = [
            examples.lender(np.random.default_rng(seed), 0) for seed in range(4000)
        ]
        self.assertAlmostEqual(
            np.mean([lender < 25 for lender in drawn]), 25**0.5 / roots, delta=0.015
        )

    def test_a_song_never_gets_its_own_band_when_that_is_asked(self) -> None:
        for by_maker in (False, True):
            for never in (False, True):
                examples = made_examples(
                    ("instrumental",),
                    {"song": "one"},
                    Recipe(bands_by_maker=by_maker, never_own_band=never),
                )
                examples.lenders, examples.lent = ([0, 2, 5], np.ones(3) / 3)
                drawn = {
                    examples.lender(np.random.default_rng(seed), 2)
                    for seed in range(200)
                }
                self.assertEqual(drawn, {0, 5} if never else {0, 2, 5})

    def test_songs_with_one_voice_do_not_push_out_the_songs_with_all(self) -> None:
        rich = [
            singer_and_voices("a", "double_harmony", "backing"),
            singer_and_voices("a", "double_harmony", "backing"),
        ]
        shares = Recipe().shares
        for lonely in (1, 40):
            drawn = chances(
                rich + [singer_and_voices(str(i)) for i in range(lonely)], shares
            )
            self.assertAlmostEqual(
                float(drawn[:2].sum()),
                shares["both"] / (shares["both"] + shares["lead"]),
            )

    def test_a_song_with_all_voices_in_one_file_keeps_its_weight_when_more_come(
        self,
    ) -> None:
        others = [
            singer_and_voices("a", "double_harmony", "backing"),
            singer_and_voices("b", "backing"),
            singer_and_voices("c"),
        ]
        for count, share in ((1, 0.008), (10, 0.08), (19, 0.152), (25, 0.2), (40, 0.2)):
            songs = others + [
                {"singer": f"new {i}", "stems": {"voices": {}, "instrumental": {}}}
                for i in range(count)
            ]
            drawn = chances(songs, shares_by_count(songs, Recipe(one_file=0.008)))
            self.assertAlmostEqual(float(drawn[3:].sum()), share)
            self.assertAlmostEqual(float(drawn[0] / drawn[2]), 0.4 / 0.25)
            self.assertEqual(shares_by_count(songs, Recipe()), Recipe().shares)

    def test_a_decoded_file_is_the_same_sound_and_is_made_once(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root, wave = (
                pathlib.Path(folder),
                np.random.default_rng(0).uniform(-1, 1, (3 * RATE, 2)),
            )
            sf.write(root / "one.flac", wave, RATE, subtype="PCM_24")
            pinned = {
                "file": "one.flac",
                "sha256": hashlib.sha256((root / "one.flac").read_bytes()).hexdigest(),
            }
            for gain in (0.0, -3.5):
                plain, first = (
                    read_file(root, pinned, gain),
                    read_file(root, pinned, gain, root),
                )
                self.assertTrue(torch.equal(plain, first))
            (root / "one.flac").unlink()
            again = read_file(root, pinned, -3.5, root)
            self.assertTrue(torch.equal(plain, again))
            self.assertEqual(len(list(root.iterdir())), 2)
            del first, again

    def test_a_file_that_is_not_the_pinned_one_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "lead.flac"
            sf.write(path, np.zeros((RATE, 2)), RATE)
            pinned = {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            song = {"stems": {"dry_lead": pinned}}
            self.assertEqual(read_song(path.parent, song)["dry_lead"].shape, (2, RATE))
            sf.write(path, np.ones((RATE, 2)) / 2, RATE)
            with self.assertRaises(ValueError):
                read_song(path.parent, song)


if __name__ == "__main__":
    unittest.main()
