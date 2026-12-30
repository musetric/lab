from __future__ import annotations

import torch
from torch.nn import functional

FFT, HOP = (4096, 882)
SHORT_FFT, SHORT_HOP, AROUND = (1024, 256, (3, 5))
NOTHING = 1e-20


def evened(power: torch.Tensor, bins: int, frames: int) -> torch.Tensor:
    return functional.avg_pool2d(
        power[None, None],
        (bins, frames),
        1,
        (bins // 2, frames // 2),
        count_include_pad=False,
    )[0, 0]


def at_the_edges(
    first: torch.Tensor, left: torch.Tensor, *parts: torch.Tensor
) -> list[torch.Tensor]:
    window = torch.hann_window(SHORT_FFT, device=first.device)
    spectrum = torch.stft(
        first, SHORT_FFT, SHORT_HOP, window=window, return_complex=True
    )
    level = evened(spectrum.abs().square().mean(0) / window.square().sum(), *AROUND)
    each = FFT // SHORT_FFT
    left = left[: FFT // 2].reshape(SHORT_FFT // 2, each, -1).mean(1)
    left = functional.interpolate(
        torch.cat([left, left[-1:]])[None],
        size=spectrum.shape[-1],
        mode="linear",
        align_corners=True,
    )[0]
    sound = (level - left).clamp(min=0) / (level + NOTHING)
    spectra = [
        spectrum,
        *(
            torch.stft(part, SHORT_FFT, SHORT_HOP, window=window, return_complex=True)
            for part in parts
        ),
    ]
    return [
        torch.istft(
            each * sound, SHORT_FFT, SHORT_HOP, window=window, length=first.shape[1]
        )
        for each in spectra
    ]


def kept_by_hand(
    wave: torch.Tensor, noise: torch.Tensor, sound: torch.Tensor, *parts: torch.Tensor
) -> list[torch.Tensor]:
    window = torch.hann_window(FFT, device=wave.device)
    share = sound / (sound + noise + NOTHING)
    shared = [
        torch.istft(
            torch.stft(part, FFT, HOP, window=window, return_complex=True) * share,
            FFT,
            HOP,
            window=window,
            length=wave.shape[1],
        )
        for part in (wave, *parts)
    ]
    kept = at_the_edges(shared[0], noise * share.square(), *shared[1:])
    return kept[1:] if parts else kept


def taken_by_hand(
    wave: torch.Tensor, noise: torch.Tensor, sound: torch.Tensor
) -> torch.Tensor:
    return wave - kept_by_hand(wave, noise, sound)[0]


def over_the_noise(power: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return (evened(power, *AROUND) - noise).clamp(min=0)
