from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SAMPLES_PER_TOKEN,
    Attention,
    Feed,
    GridBlock,
    Norm,
    SongNetwork,
    gelu,
    rotation,
)


@dataclass(frozen=True)
class SongRoformerConfig:
    fft: int = 2048
    hop: int = 441
    frames: int = 1098
    width: int = 160
    bands: int = 60
    heads: int = 4
    depth: int = 6
    frames_per_token: int = 2
    narrow: int = 64
    song_width: int = 192
    song_heads: int = 4
    song_depth: int = 4

    @property
    def window(self) -> int:
        return self.hop * (self.frames - 1)


def mel_edges(bands: int, bins: int, fft: int) -> list[int]:
    top = torch.log10(torch.tensor(1 + RATE / 2 / 700))
    hertz = 700 * (10 ** torch.linspace(0, float(top), bands + 2) - 1)
    edges = (hertz * fft / RATE).round().long().tolist()
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    edges[-1] = bins
    return edges


class SmallBlock(nn.Module):

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.part = width // heads
        self.time, self.after_time = (Attention(width, heads), Feed(width))
        self.band, self.after_band = (Attention(width, heads), Feed(width))

    def forward(self, x, tokens, tokens_at):
        batch, frames, bands, width = x.shape
        in_window = rotation(torch.arange(frames, device=x.device), self.part)
        in_frame = rotation(torch.arange(bands, device=x.device), self.part)
        y = x.transpose(1, 2).reshape(batch * bands, frames, width)
        y = y + self.time(y, in_window)
        y = y + self.after_time(y)
        y = (
            y.reshape(batch, bands, frames, width)
            .transpose(1, 2)
            .reshape(batch * frames, bands, width)
        )
        y = y + self.band(y, in_frame)
        y = y + self.after_band(y)
        return y.reshape(batch, frames, bands, width)


class SongRoformer(SongNetwork):

    def __init__(self, config: SongRoformerConfig | None = None) -> None:
        config = config or SongRoformerConfig()
        super().__init__(config)
        bins, width = (config.fft // 2 + 1, config.width)
        edges = mel_edges(config.bands, bins, config.fft)
        self.places = [(edges[i], edges[i + 2]) for i in range(config.bands)]
        shared = torch.zeros(bins)
        for start, end in self.places:
            shared[start:end] += 1
        self.register_buffer(
            "shared", shared.clamp(min=1).reciprocal(), persistent=False
        )
        cells = [
            4 * config.frames_per_token * (end - start) for start, end in self.places
        ]
        self.enter = nn.ModuleList(
            nn.Sequential(Norm(-1), nn.Linear(count, width)) for count in cells
        )
        self.grid = nn.ModuleList(
            (
                GridBlock(width, config.heads, config.song_width)
                if i % 2
                else SmallBlock(width, config.heads)
            )
            for i in range(config.depth)
        )
        self.sounding = nn.Sequential(Norm(-1), nn.Linear(width, self.masks))
        self.head = nn.Sequential(
            Norm(-1),
            nn.Linear(width, 2 * width),
            gelu(),
            nn.Linear(2 * width, self.masks * config.narrow),
        )
        self.leave = nn.ParameterList(
            nn.Parameter(torch.zeros(self.masks, config.narrow, count))
            for count in cells
        )

    def spare_memory(self, levels: int = 1) -> None:
        for block in self.grid if levels else ():
            block.forward = partial(checkpoint, block.forward, use_reentrant=False)

    def network(
        self, spectrum: torch.Tensor, tokens: torch.Tensor, start: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, rows, frames, _ = spectrum.shape
        together = self.config.frames_per_token
        x = functional.pad(
            spectrum.reshape(batch, rows // 2, 2, frames, 2),
            (0, 0, 0, -frames % together),
        )
        x = x * (x.square().sum((2, 4), keepdim=True) + 1e-08) ** (-0.25)
        count = x.shape[3] // together
        x = x.permute(0, 3, 1, 2, 4).reshape(batch, count, together, rows // 2, 4)
        x = torch.stack(
            [
                enter(x[:, :, :, a:b].flatten(2))
                for enter, (a, b) in zip(self.enter, self.places, strict=False)
            ],
            2,
        )
        tokens_at = start[:, None] + torch.arange(count, device=x.device) * (
            together * self.config.hop / SAMPLES_PER_TOKEN
        )
        for block in self.grid:
            x = block(x, tokens, tokens_at)
        sounding = self.sounding(x.mean(2))
        x = self.head(x).reshape(
            batch, count, len(self.places), self.masks, self.config.narrow
        )
        masks = x.new_zeros(batch, self.masks, count, together, rows // 2, 4)
        for i, (a, b) in enumerate(self.places):
            part = torch.einsum("btmn,mnc->bmtc", x[:, :, i], self.leave[i])
            masks[..., a:b, :] = masks[..., a:b, :] + part.reshape(
                batch, self.masks, count, together, b - a, 4
            )
        masks = masks * self.shared[:, None]
        masks = masks.reshape(batch, self.masks, count * together, rows // 2, 2, 2)[
            :, :, :frames
        ]
        return (
            masks.permute(0, 1, 3, 4, 2, 5).reshape(batch, self.masks, rows, frames, 2),
            sounding,
        )
