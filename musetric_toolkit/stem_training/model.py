# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

DIRECT_STEMS = ("dry_lead", "fx", "double_harmony", "backing", "noise")
OUTPUT_STEMS = (*DIRECT_STEMS, "instrumental")


@dataclass(frozen=True)
class SeparatorConfig:
    n_fft: int = 2048
    hop: int = 441
    base_channels: int = 32
    levels: int = 3


class ConvBlock(nn.Module):

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class MaskUNet(nn.Module):

    def __init__(
        self, in_channels: int, out_channels: int, base: int, levels: int
    ) -> None:
        super().__init__()
        widths = [base * 2**i for i in range(levels + 1)]
        self.stem = ConvBlock(in_channels, widths[0])
        self.encoders = nn.ModuleList(
            ConvBlock(widths[i], widths[i]) for i in range(levels)
        )
        self.downs = nn.ModuleList(
            nn.Conv2d(widths[i], widths[i + 1], 2, stride=2) for i in range(levels)
        )
        self.middle = ConvBlock(widths[levels], widths[levels])
        self.ups = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2)
            for i in reversed(range(levels))
        )
        self.decoders = nn.ModuleList(
            ConvBlock(2 * widths[i], widths[i]) for i in reversed(range(levels))
        )
        self.head = nn.Conv2d(widths[0], out_channels, 1)
        self.levels = levels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downs, strict=True):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for up, decoder, skip in zip(
            self.ups, self.decoders, reversed(skips), strict=True
        ):
            x = up(x)
            x = decoder(torch.cat((x, skip), dim=1))
        return self.head(x)


class Separator(nn.Module):

    def __init__(self, config: SeparatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or SeparatorConfig()
        self.n_bins = self.config.n_fft // 2 + 1
        self.multiple = 2**self.config.levels
        self.register_buffer(
            "window", torch.hann_window(self.config.n_fft), persistent=False
        )
        self.unet = MaskUNet(
            in_channels=4,
            out_channels=len(DIRECT_STEMS) * 4,
            base=self.config.base_channels,
            levels=self.config.levels,
        )

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        batch, channels, length = mixture.shape
        if channels != 2:
            raise ValueError(f"expected a stereo mixture, got {channels} channels")
        config = self.config
        spec = torch.stft(
            mixture.reshape(batch * 2, length),
            config.n_fft,
            config.hop,
            window=self.window,
            center=True,
            return_complex=True,
        )
        frames = spec.shape[-1]
        spec = spec.reshape(batch, 2, self.n_bins, frames)
        features = torch.stack((spec.real, spec.imag), dim=2).reshape(
            batch, 4, self.n_bins, frames
        )
        padded_bins = -(-self.n_bins // self.multiple) * self.multiple
        padded_frames = -(-frames // self.multiple) * self.multiple
        x = functional.pad(
            features, (0, padded_frames - frames, 0, padded_bins - self.n_bins)
        )
        logits = self.unet(x)[:, :, : self.n_bins, :frames]
        masks = logits.reshape(batch, len(DIRECT_STEMS), 2, 2, self.n_bins, frames)
        mask_re = masks[:, :, :, 0]
        mask_im = masks[:, :, :, 1]
        x_re = spec.real.unsqueeze(1)
        x_im = spec.imag.unsqueeze(1)
        direct = torch.complex(
            mask_re * x_re - mask_im * x_im, mask_re * x_im + mask_im * x_re
        )
        residual = spec.unsqueeze(1) - direct.sum(dim=1, keepdim=True)
        stems = torch.cat((direct, residual), dim=1)
        flat = stems.reshape(batch * len(OUTPUT_STEMS) * 2, self.n_bins, frames)
        waves = torch.istft(
            flat,
            config.n_fft,
            config.hop,
            window=self.window,
            center=True,
            length=length,
        )
        return waves.reshape(batch, len(OUTPUT_STEMS), 2, length)
