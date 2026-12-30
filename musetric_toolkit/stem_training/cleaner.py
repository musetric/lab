from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SAMPLES_PER_TOKEN,
    SILENCE,
    STEMS,
    SongUNet,
    SongUNetConfig,
)

REVERB, NOISE, CLEAN = range(3)
OUTPUTS = ("reverb", "noise")
FFTS = (512, 1024, 2048, 4096)
POWER, QUIET = (0.3, 1e-08)
SIZES_TOO, OPEN = (0.2, 4.0)
BLOCK_SECONDS, OVERLAP_SECONDS = (80, 1.5)


@dataclass(frozen=True)
class CleanerConfig(SongUNetConfig):
    frames: int = 272
    masks: int = len(OUTPUTS)
    gates: int = 1


class Cleaner(SongUNet):

    def __init__(self, config: CleanerConfig | None = None) -> None:
        super().__init__(config or CleanerConfig())

    def spectrum(self, waves: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            waves.flatten(0, -2),
            self.config.fft,
            self.config.hop,
            window=self.taper,
            return_complex=True,
        ).unflatten(0, waves.shape[:-1])

    def masks_of(
        self, spectrum: torch.Tensor, levels: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        batch, sides, bins, frames = spectrum.shape
        rows = (
            torch.view_as_real(spectrum / self.taper.square().sum().sqrt())
            .transpose(1, 2)
            .reshape(batch, bins * sides, frames, 2)
        )
        with torch.autocast(spectrum.device.type, torch.bfloat16):
            said, _ = self.network(rows, self.song(levels), start / SAMPLES_PER_TOKEN)
        said = said.float()
        masks = (
            said[:, : self.masks]
            * said[:, self.masks].movedim(-1, 1)[:, : self.masks, ..., None].sigmoid()
        )
        return (
            torch.view_as_complex(masks.contiguous())
            .reshape(batch, self.masks, bins, sides, frames)
            .transpose(2, 3)
        )

    def through(
        self, masks: torch.Tensor, spectrum: torch.Tensor, length: int
    ) -> torch.Tensor:
        parts = masks * spectrum[:, None]
        waves = torch.istft(
            parts.flatten(0, 2),
            self.config.fft,
            self.config.hop,
            window=self.taper,
            length=length,
        )
        return waves.reshape(*parts.shape[:3], length)

    def forward(
        self, windows: torch.Tensor, levels: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        spectrum = self.spectrum(windows)
        waves = self.through(
            self.masks_of(spectrum, levels, start), spectrum, windows.shape[-1]
        )
        return torch.cat((waves, windows[:, None] - waves.sum(1, keepdim=True)), 1)

    @torch.no_grad()
    def taken_out(
        self, wave: torch.Tensor, parts: torch.Tensor | None = None, batch: int = 8
    ) -> torch.Tensor:
        parts = wave[None] if parts is None else parts
        length, window, block = (
            wave.shape[1],
            self.config.window,
            BLOCK_SECONDS * RATE,
        )
        overlap = int(OVERLAP_SECONDS * RATE)
        step, level = (window - overlap, wave.square().mean().sqrt())
        out = wave.new_zeros(len(parts), self.masks, 2, length + window)
        if level < SILENCE:
            return out[..., :length]
        padded, given = (
            functional.pad(wave / level, (overlap, window)),
            functional.pad(parts, (overlap, window)),
        )
        fade, weight = (
            torch.ones(window, device=wave.device),
            wave.new_zeros(length + window),
        )
        rise = (
            torch.linspace(0, torch.pi / 2, overlap + 2, device=wave.device)[1:-1]
            .sin()
            .square()
        )
        fade[:overlap], fade[step:] = (rise, rise.flip(0))
        for starts in torch.arange(0, length + overlap, step).split(batch):
            begins = [
                max(0, min(start - overlap + window // 2 - block // 2, length - block))
                for start in starts.tolist()
            ]
            levels = torch.stack(
                [
                    self.song_levels(wave[:, begin : begin + block] / level)
                    for begin in begins
                ]
            )
            within = (starts - overlap - torch.tensor(begins)).to(
                wave.device, torch.float32
            )
            masks = self.masks_of(
                self.spectrum(
                    torch.stack([padded[:, start : start + window] for start in starts])
                ),
                levels,
                within,
            )
            for start, mask in zip(starts.tolist(), masks, strict=False):
                pieces = self.spectrum(given[..., start : start + window])
                found = (
                    self.through(
                        mask[None].expand(len(parts), *mask.shape), pieces, window
                    )
                    * fade
                )
                first = max(0, overlap - start)
                at = start - overlap + first
                size = min(window - first, out.shape[-1] - at)
                out[..., at : at + size] += found[..., first : first + size]
                weight[at : at + size] += fade[first : first + size]
        return out[..., :length] / weight[:length]


@torch.no_grad()
def begun_from(model: Cleaner, weights: dict[str, torch.Tensor]) -> None:
    last, bands, state = (
        f"head.{len(model.head) - 1}",
        model.config.bands,
        model.state_dict(),
    )
    for kind in ("weight", "bias"):
        old = weights[f"{last}.{kind}"]
        old = old.reshape(bands, len(STEMS) - 1, 2, 2, *old.shape[1:])
        new = torch.zeros(bands, model.cuts, 2, 2, *old.shape[4:], device=old.device)
        new[:, REVERB], new[:, NOISE] = (old[:, STEMS.index("fx")], -old.sum(1))
        if kind == "bias":
            new[:, NOISE, :, 0] += 1
            new[:, model.masks :] = OPEN
        state[f"{last}.{kind}"] = new.flatten(0, 3)
    for name, value in weights.items():
        if not name.startswith((last, "sounding", "whose", "together")):
            state[name] = value
    model.load_state_dict(state)


def squeezed(waves: torch.Tensor, fft: int) -> torch.Tensor:
    window = torch.hann_window(fft, device=waves.device)
    spectrum = (
        torch.stft(
            waves.flatten(0, -2), fft, fft // 4, window=window, return_complex=True
        )
        / window.square().sum().sqrt()
    )
    parts = torch.view_as_real(spectrum)
    return (
        parts * (parts.square().sum(-1, keepdim=True) + QUIET) ** ((POWER - 1) / 2)
    ).unflatten(0, waves.shape[:-1])


def by_ear(fft: int, device: torch.device) -> torch.Tensor:
    share = 1 / (
        24.7 * (0.00437 * torch.arange(fft // 2 + 1, device=device) * RATE / fft + 1)
    )
    return share / share.sum()


def sums_of(stems: torch.Tensor) -> torch.Tensor:
    reverb, noise, clean = stems.unbind(1)
    return torch.stack((reverb, noise, clean, clean + noise, clean + reverb), 1)


def asked(reverb: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (reverb, noise, reverb & noise, reverb & ~noise, noise & ~reverb), 1
    )


def frames_inside(where: torch.Tensor, fft: int) -> torch.Tensor:
    outside = functional.pad(1 - where[:, None], (fft // 2, fft // 2), mode="replicate")
    return 1 - functional.max_pool1d(outside, fft, fft // 4)[:, 0]


def error_of(
    found: torch.Tensor,
    wanted: torch.Tensor,
    sized: torch.Tensor,
    inside: torch.Tensor,
    fft: int,
) -> torch.Tensor:
    a, b = (squeezed(found, fft), squeezed(wanted, fft))
    cells = (a - b).square().sum(-1).add(QUIET).sqrt()
    apart = (
        (a.square().sum(-1) + QUIET).sqrt() - (b.square().sum(-1) + QUIET).sqrt()
    ).abs()
    cells = (cells + SIZES_TOO * sized[:, None, None, None] * apart) * inside[
        :, None, None
    ]
    return (cells.mean((1, 3)) * by_ear(fft, found.device)).sum(1)


def backward(
    found: torch.Tensor,
    wanted: torch.Tensor,
    reverb: torch.Tensor,
    noise: torch.Tensor,
    where: torch.Tensor | None = None,
) -> torch.Tensor:
    which = asked(reverb, noise)
    where = found.new_ones(len(found), found.shape[-1]) if where is None else where
    sized = (
        torch.arange(which.shape[1], device=found.device)
        .ne(NOISE)
        .float()
        .expand(which.shape)[which]
    )
    leaf, told = (found.detach().requires_grad_(), found.new_zeros(which.shape))
    aims = sums_of(wanted)[which]
    for fft in FFTS:
        inside = frames_inside(where, fft)[:, None].expand(*which.shape, -1)[which]
        errors = error_of(sums_of(leaf)[which], aims, sized, inside, fft) / len(FFTS)
        (errors.sum() / len(found)).backward()
        told[which] += errors.detach()
    found.backward(leaf.grad)
    return told
