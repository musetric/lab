from __future__ import annotations

import copy
import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import (
    BINS,
    HALVINGS,
    NORM_FLOOR,
    SAMPLES_PER_TOKEN,
    SongUNet,
    rotate,
    rotation,
)

HALF_HEADROOM = 8
CALM = 32
MOST_ROWS = 1500
MOST_SOFTMAX_ROWS = 60000


def cells_first(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1)


def channels_first(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 3, 1, 2)


def across_bins(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 3, 2, 1)


def gelu(x: torch.Tensor) -> torch.Tensor:
    return functional.gelu(x, approximate="tanh")


def unit_rows(x: torch.Tensor) -> torch.Tensor:
    power = x.float().square().mean(-1, keepdim=True)
    return x * torch.rsqrt(power + NORM_FLOOR).to(x.dtype)


def unit_cells(x: torch.Tensor, floor: float = NORM_FLOOR) -> torch.Tensor:
    count = x.shape[-1]
    power = x.square() @ torch.full((count, 1), HALF_HEADROOM / count, dtype=x.dtype)
    return x * torch.rsqrt(power.float() / HALF_HEADROOM + floor).to(x.dtype)


def convolution(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return cells_first(layer(channels_first(x)))


def product(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Linear:
    layer = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=bias is not None,
        device=weight.device,
        dtype=weight.dtype,
    )
    layer.weight.data = weight[:, :, 0, 0].detach().clone()
    if bias is not None:
        layer.bias.data = bias.detach().clone()
    return layer.requires_grad_(False)


class OfPieces(nn.Module):

    def __init__(self, layer: nn.Conv2d, widths: list[int]) -> None:
        super().__init__()
        self.products = nn.ModuleList(
            product(weight) for weight in layer.weight.split(widths, 1)
        )
        self.register_buffer("bias", layer.bias.detach().clone())

    def forward(self, *pieces: torch.Tensor) -> torch.Tensor:
        total = self.products[0](pieces[0])
        for layer, piece in zip(self.products[1:], pieces[1:], strict=False):
            total = total + layer(piece)
        return total + self.bias


class InHalves(nn.Module):

    def __init__(self, layer: nn.Conv2d) -> None:
        super().__init__()
        self.products = nn.ModuleList(
            product(*half)
            for half in zip(layer.weight.chunk(2), layer.bias.chunk(2), strict=False)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [layer(x) for layer in self.products]


def joined(pieces: list[torch.Tensor], axis: int) -> torch.Tensor:
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, axis)


def attention(  # noqa: PLR0913
    layer: nn.Module, x, at, source=None, source_at=None, unit=unit_rows
) -> torch.Tensor:
    batch, count, width = x.shape
    heads, part = (layer.heads, width // layer.heads)

    def by_head(y: torch.Tensor) -> torch.Tensor:
        rows = y.shape[1]
        return (
            y.reshape(batch, rows, heads, part)
            .transpose(1, 2)
            .reshape(batch * heads, rows, part)
        )

    x = unit(x)
    query = rotate(by_head(layer.query(x)), at)
    key, value = layer.key_value(x if source is None else source).chunk(2, -1)
    key = rotate(by_head(key), at if source_at is None else source_at).transpose(1, 2)
    value = by_head(value)
    in_parts = (
        -(-batch // -(-batch * heads * min(count, MOST_ROWS) // MOST_SOFTMAX_ROWS))
        * heads
    )
    found = [
        joined(
            [
                (rows * torch.tensor(part ** (-0.5), dtype=x.dtype) @ keys).softmax(-1)
                @ values
                for rows in some.split(-(-count // -(-count // MOST_ROWS)), 1)
            ],
            1,
        )
        for some, keys, values in zip(
            *(whole.split(in_parts) for whole in (query, key, value)), strict=False
        )
    ]
    found = joined(found, 0)
    return layer.out(
        found.reshape(batch, heads, count, part)
        .transpose(1, 2)
        .reshape(batch, count, width)
    )


def feed(layer: nn.Module, x: torch.Tensor, unit=unit_rows) -> torch.Tensor:
    return layer.body[3](gelu(layer.body[1](unit(x))))


def time_block(block: nn.Module, x: torch.Tensor, floor: float) -> torch.Tensor:
    _, bins, frames, width = x.shape
    in_window, unit = (
        rotation(torch.arange(frames, device=x.device), block.part),
        partial(unit_cells, floor=floor),
    )
    y = x.reshape(bins, frames, width)
    y = y + attention(block.time, y, in_window, unit=unit)
    return (y + feed(block.after, y, unit)).reshape(x.shape)


def grid_block(block: nn.Module, x, tokens, tokens_at) -> torch.Tensor:
    _, frames, bands, width = x.shape
    in_window = rotation(torch.arange(frames, device=x.device), block.part)
    in_frame = rotation(torch.arange(bands, device=x.device), block.part)
    token = rotation(torch.arange(tokens.shape[1], device=x.device), block.part)
    in_song = rotation(
        (tokens_at[:, :, None] + torch.zeros(1, 1, bands, device=x.device)).reshape(
            1, frames * bands
        ),
        block.part,
    )
    y = x.transpose(1, 2).reshape(bands, frames, width)
    y = y + attention(block.time, y, in_window)
    y = y + feed(block.after_time, y)
    y = (
        y.reshape(1, bands, frames, width)
        .transpose(1, 2)
        .reshape(1, frames * bands, width)
    )
    y = y + attention(block.song, y, in_song, tokens, token)
    y = y.reshape(frames, bands, width)
    y = y + attention(block.band, y, in_frame)
    y = y + feed(block.after_band, y)
    return y.reshape(1, frames, bands, width)


def conv_block(
    block: nn.Module, x: torch.Tensor, floor: float = NORM_FLOOR
) -> torch.Tensor:
    x = x + convolution(
        block.near[3], gelu(convolution(block.near[1], unit_cells(x, floor)))
    )
    narrow, wide = (block.across[0], block.across[2])
    y = across_bins(unit_cells(x, floor) * cells_first(block.norm.gain).to(x.dtype))
    y = functional.linear(
        gelu(functional.linear(y, narrow.weight, narrow.bias)), wide.weight, wide.bias
    )
    return x + across_bins(y)


@torch.no_grad()
def loudest_cells(network: SongUNet, *inputs: torch.Tensor) -> list[float]:
    levels = [list(encoder) for encoder in network.encoders] + [
        [decoder] for decoder in network.decoders
    ]
    norms = [
        (at, norm)
        for at, blocks in enumerate(levels)
        for block in blocks
        for norm in (block.near[0], block.norm)
    ]
    loudest = [0.0] * len(levels)

    def hear(at: int, numbers: int = 1):

        def heard(_, given: tuple[torch.Tensor, ...]) -> None:
            loudest[at] = max(
                loudest[at], float(given[0].float().square().mean(numbers).max().sqrt())
            )

        return heard

    hooks = [
        norm.register_forward_pre_hook(hear(at))
        for at, norm in [*norms, (HALVINGS, network.head[0])]
    ]
    hooks += [
        norm.register_forward_pre_hook(hear(HALVINGS + at, -1))
        for at, blocks in enumerate(network.over_time)
        for block in blocks
        for norm in (block.time.norm, block.after.body[0])
    ]
    network.network(*inputs)
    for hook in hooks:
        hook.remove()
    return loudest


def calming(loudest: list[float]) -> tuple[int, ...]:
    return tuple(
        2 ** max(0, math.ceil(math.log2(max(size, 1.0) / CALM))) for size in loudest
    )


@torch.no_grad()
def calmed(network: SongUNet, by: tuple[int, ...]) -> SongUNet:
    network = copy.deepcopy(network)
    for level in range(HALVINGS):
        down, up = (by[level], by[HALVINGS + level])
        into = network.downs[level - 1] if level else network.enter
        join = network.joins[level]
        for times, blocks, entry in (
            (down, network.encoders[level], into),
            (up, [network.decoders[level]], join),
        ):
            for layer in (
                entry,
                *(
                    layer
                    for block in blocks
                    for layer in (block.near[3], block.across[2])
                ),
            ):
                for weight in layer.parameters():
                    weight.div_(times)
        for block in network.over_time[level]:
            for weight in (block.time.out.weight, *block.after.body[3].parameters()):
                weight.mul_(block.by / up)
            block.by = 1.0
        network.downs[level].weight.mul_(down)
        join.weight[:, join.out_channels :].mul_(down)
        if level:
            network.ups[level - 1].weight.mul_(up)
    return network


class WindowForm(nn.Module):

    def __init__(
        self, network: SongUNet, by: tuple[int, ...] = (1,) * 2 * HALVINGS
    ) -> None:
        super().__init__()
        if network.config.streams or network.config.upper:
            raise ValueError("streams and upper blocks have no phone form yet")
        self.net = network = calmed(network, by)
        self.floors = [NORM_FLOOR / times**2 for times in by]
        self.joins = nn.ModuleList(
            OfPieces(layer, [layer.out_channels] * 2) for layer in network.joins
        )
        self.head_in = InHalves(network.head[1])
        self.head_out = OfPieces(network.head[3], [network.config.width] * 2)
        self.gate = (
            OfPieces(network.gate, [network.config.width] * 2)
            if network.config.gate
            else None
        )

    def forward(
        self, stft_repr: torch.Tensor, song_tokens: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        net, config = (self.net, self.net.config)
        dtype = net.enter.weight.dtype
        frames, bands, bins = (stft_repr.shape[2], config.bands, BINS // config.bands)
        padded = frames + -frames % 2**HALVINGS
        tokens = song_tokens.to(dtype)
        x = stft_repr[:, : 2 * BINS]
        power = x[..., :1].square() + x[..., 1:].square() + 1e-08
        x = functional.pad((x * power ** (-0.25)).to(dtype), (0, 0, 0, padded - frames))
        x = (
            net.neighbours_meet(x.reshape(1, bands, bins, 2, padded, 2), 1, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(1, bins, padded, 4 * bands)
        )
        x = convolution(net.enter, x)
        skips = []
        for encoder, down, floor in zip(
            net.encoders, net.downs, self.floors, strict=False
        ):
            for block in encoder:
                x = conv_block(block, x, floor)
            skips.append(x)
            x = convolution(down, x)
        x = x.transpose(1, 2)
        pace = 2**HALVINGS * config.hop / SAMPLES_PER_TOKEN
        tokens_at = start[:, None] + torch.arange(
            x.shape[1], device=x.device
        ) * torch.tensor(pace)
        for block in net.grid:
            x = grid_block(block, x, tokens, tokens_at)
        x = x.transpose(1, 2)
        for i in reversed(range(HALVINGS)):
            x = self.joins[i](convolution(net.ups[i], x), skips[i])
            for block in net.over_time[i]:
                x = time_block(block, x, self.floors[HALVINGS + i])
            x = conv_block(net.decoders[i], x, self.floors[HALVINGS + i])
        halves = [
            gelu(half) for half in self.head_in(unit_cells(x, self.floors[HALVINGS]))
        ]
        masks = self.head_out(*halves)[:, :, :frames].reshape(
            1, bins, frames, bands, net.cuts, 2, 2
        )
        if self.gate:
            gates = 2 * self.gate(*halves)[:, :, :frames].sigmoid().reshape(
                1, bins, frames, bands, net.masks, 2, 1
            )
            masks = torch.cat(
                (masks[..., : net.masks, :, :] * gates, masks[..., net.masks :, :, :]),
                4,
            )
        masks = net.neighbours_meet(masks, 3, 1).permute(0, 4, 3, 1, 5, 2, 6)
        low = 2 * config.voiceless
        masks = masks.reshape(1, net.cuts, 2 * BINS, frames, 2)
        if net.cuts == net.masks:
            return functional.pad(masks[:, :, low:], (0, 0, 0, 0, low, 2)).float()
        voices, others = (
            functional.pad(masks[:, : net.masks, low:], (0, 0, 0, 0, low, 2)),
            functional.pad(masks[:, net.masks :], (0, 0, 0, 0, 0, 2)),
        )
        return torch.cat((voices, others), 1).float()


class SongForm(nn.Module):

    def __init__(self, network: SongUNet) -> None:
        super().__init__()
        self.song = network.song

    def forward(self, song_bands: torch.Tensor) -> torch.Tensor:
        song = self.song
        _, sides, high, long = song_bands.shape
        x = song_bands.to(song.front[0].weight.dtype)
        x = torch.cat(
            [x[:, side].reshape(1, high, long, 1) for side in range(sides)], -1
        )
        for layer in song.front:
            x = convolution(layer, x) if isinstance(layer, nn.Conv2d) else gelu(x)
        x = x.reshape(1, -1, x.shape[-1])
        at = rotation(torch.arange(x.shape[1], device=x.device), song.part)
        for listen, think in song.blocks:
            x = x + attention(listen, x, at)
            x = x + feed(think, x)
        return unit_rows(x).float()
