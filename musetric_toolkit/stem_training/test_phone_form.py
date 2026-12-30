from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from musetric_toolkit.stem_training.phone_form import (
    CALM,
    HALF_HEADROOM,
    SongForm,
    WindowForm,
    calming,
    loudest_cells,
    unit_cells,
    unit_rows,
)
from musetric_toolkit.stem_training.song_unet import (
    LEVEL_BANDS,
    LEVELS_PER_TOKEN,
    SongUNet,
    SongUNetConfig,
    every_second_turned,
)

SMALL = SongUNetConfig(
    width=16,
    heads=4,
    depth=2,
    frames=30,
    song_width=32,
    song_heads=2,
    song_depth=1,
    voiceless=4,
)


def random_network(**changed) -> SongUNet:
    torch.manual_seed(1)
    network = SongUNet(replace(SMALL, **changed)).eval()
    with torch.no_grad():
        for weight in network.parameters():
            weight.add_(torch.randn_like(weight) * 0.02)
    return network


class PhoneForm(unittest.TestCase):

    def test_it_is_the_network(self):
        self.same(random_network())

    def test_it_is_the_network_with_a_noise_output_too(self):
        self.assertEqual(self.same(random_network(noise=True)).shape[1], 5)

    def test_it_is_the_network_with_a_gate_too(self):
        gated = random_network(gate=True, noise=True)
        self.assertGreater(float(gated.gate.weight.detach().abs().min()), 0)
        self.same(gated)

    def test_it_is_the_network_with_blocks_over_time_too(self):
        longer = random_network(over_time=(0, 1, 2), over_time_by=(1.0, 8.0, 32.0))
        self.assertGreater(
            float(longer.over_time[1][0].time.out.weight.detach().abs().min()), 0
        )
        self.same(longer)

    def test_it_is_the_network_with_every_second_band_turned_over_too(self):
        turned = self.same(random_network(turned=True, gate=True, noise=True))
        self.assertGreater(
            float(
                (turned - self.same(random_network(gate=True, noise=True))).abs().max()
            ),
            0.001,
        )

    @torch.no_grad()
    def test_the_two_sides_of_an_edge_meet_when_every_second_band_is_turned_over(self):
        steps = {}
        for turned in (False, True):
            network = random_network(turned=turned)
            last = network.head[-1]
            for weight in (last.weight, last.bias):
                weight.copy_(
                    weight.unflatten(0, (4, -1))[:1]
                    .expand(4, *weight.unflatten(0, (4, -1)).shape[1:])
                    .flatten(0, 1)
                )
            _, rows, tokens, start = self.inputs(network)
            masks = network.network(rows, tokens, start)[0].unflatten(2, (-1, 2))
            steps[turned] = [
                float((masks[:, :, edge] - masks[:, :, edge - 1]).abs().max())
                for edge in (512, 1024, 1536)
            ]
        self.assertEqual(steps[True], [0.0] * 3)
        self.assertGreater(min(steps[False]), 0.001)

    @torch.no_grad()
    def test_turned_over_and_back_is_as_it_was(self):
        x = torch.arange(2 * 4 * 3 * 8).reshape(2, 4, 3, 8)
        turned = every_second_turned(x, 1, 3)
        self.assertEqual(turned[0, 0, 0].tolist(), x[0, 0, 0].tolist())
        self.assertEqual(turned[0, 1, 0].tolist(), x[0, 1, 0].tolist()[::-1])
        torch.testing.assert_close(every_second_turned(turned, 1, 3), x)
        torch.testing.assert_close(
            every_second_turned(x.movedim(3, 0), 2, 0).movedim(0, 3), turned
        )

    @torch.no_grad()
    def test_a_network_grown_too_loud_for_half_precision_is_calmed(self):
        network = random_network(
            gate=True, noise=True, over_time=(0, 1, 1), over_time_by=(1.0, 8.0, 32.0)
        )
        for layer in (*network.ups, network.downs[0], network.enter):
            layer.weight.mul_(12)
        _, rows, tokens, start = self.inputs(network)
        masks = network.network(rows, tokens, start)[0]
        loudest = loudest_cells(network, rows, tokens, start)
        by = calming(loudest)
        self.assertGreater(HALF_HEADROOM * max(loudest) ** 2, 65504)
        self.assertTrue(
            all(
                (size / times <= CALM for size, times in zip(loudest, by, strict=False))
            )
        )
        self.assertGreater(sum(times > 1 for times in by[:3]), 0)
        self.assertGreater(sum(times > 1 for times in by[3:]), 1)

        def off(form: torch.nn.Module) -> float:
            return float(
                (form(rows, tokens, start) - masks).square().mean().sqrt()
                / masks.square().mean().sqrt()
            )

        self.assertLess(off(WindowForm(network, by)), 1e-05)
        self.assertGreater(off(WindowForm(network).half()), 0.05)
        self.assertLess(off(WindowForm(network, by).half()), 0.01)
        torch.testing.assert_close(
            network.network(rows, tokens, start)[0], masks, rtol=0, atol=0
        )

    @torch.no_grad()
    def inputs(self, network: SongUNet) -> tuple[torch.Tensor, ...]:
        draw = torch.Generator().manual_seed(2)
        levels = torch.randn(1, 2, LEVEL_BANDS, 16 * LEVELS_PER_TOKEN, generator=draw)
        rows = torch.randn(1, SMALL.fft + 2, SMALL.frames, 2, generator=draw)
        return (levels, rows, network.song(levels), torch.tensor([3.5]))

    @torch.no_grad()
    def same(self, network: SongUNet) -> torch.Tensor:
        levels, rows, tokens, start = self.inputs(network)
        masks = network.network(rows, tokens, start)[0]
        self.assertGreater(float(masks.abs().max()), 0)
        self.assertLess(float((SongForm(network)(levels) - tokens).abs().max()), 0.0001)
        self.assertLess(
            float(
                (WindowForm(network)(rows, tokens, start) - masks).abs().max()
                / masks.abs().max()
            ),
            0.0001,
        )
        return masks

    def test_loud_cells_do_not_overflow_in_half_precision(self):
        loud = torch.full((1, 2, 2, 256), 60.0)
        for unit in (unit_cells, unit_rows):
            for size in (1.0, 0.02):
                x = loud * size
                self.assertLess(
                    float((unit(x.half()).float() - unit(x)).abs().max()), 0.01
                )
        self.assertTrue(
            torch.isinf(loud.half().square().sum(-1, dtype=torch.float16)).all()
        )


if __name__ == "__main__":
    unittest.main()
