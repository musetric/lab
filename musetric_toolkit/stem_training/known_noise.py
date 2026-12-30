from __future__ import annotations

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.stem_loss import QUIET, RESOLUTIONS, spectra

RATE = 44100
FLOOR_FFT = 4096
EDGES_HZ = (0, 150, 400, 800, 1600, 3150, 6300, 12500, 22051)
LOWEST_PART, LOWEST_BINS = (0.1, 0.25)
LOWEST_OF_NOISE = 0.105
OVER_THE_FLOOR = 10.0
OWN_HISS = 10 ** (-40 / 10)
OWN_TIMES = 2.0
AROUND_HZ, AROUND_SECONDS = (50.0, 0.3)
CELL_QUIET = 10 ** (-70 / 20)
EVEN_UP_TO_HZ = 1000.0


def bands_of(fft: int, device: torch.device) -> torch.Tensor:
    hertz = torch.arange(fft // 2 + 1, device=device) * RATE / fft
    return torch.bucketize(
        hertz,
        torch.tensor(EDGES_HZ[1:-1], device=device, dtype=hertz.dtype),
        right=True,
    )


@torch.no_grad()
def own_floor(rest: torch.Tensor) -> torch.Tensor:
    power = spectra(rest, FLOOR_FFT).abs().square()
    lowest = (
        power.kthvalue(max(1, int(LOWEST_PART * power.shape[-1])), -1).values.mean(1)
        / LOWEST_OF_NOISE
    )
    bands = bands_of(FLOOR_FFT, rest.device)
    return (
        torch.stack(
            [
                lowest[:, bands == band].quantile(LOWEST_BINS, 1)
                for band in range(len(EDGES_HZ) - 1)
            ],
            1,
        )
        / FLOOR_FFT
    )


def floor_powers(floor: torch.Tensor) -> torch.Tensor:
    widths = torch.tensor(EDGES_HZ, device=floor.device, dtype=floor.dtype).diff() / (
        RATE / 2
    )
    return floor * widths / 0.375


@torch.no_grad()
def known_cells(noise: torch.Tensor, floor: torch.Tensor, fft: int) -> torch.Tensor:
    power = noise.abs().square().mean(1)
    around = [
        2 * int(reach / 2) + 1
        for reach in (AROUND_HZ * fft / RATE, AROUND_SECONDS * 4 * RATE / fft)
    ]
    if max(around) > 1:
        power = functional.avg_pool2d(
            power[:, None],
            around,
            1,
            [side // 2 for side in around],
            count_include_pad=False,
        )[:, 0]
    own = floor[:, bands_of(fft, noise.device)] * fft
    return power > OVER_THE_FLOOR * own[..., None] + QUIET**2


def known_noise_error(
    said: torch.Tensor,
    band: torch.Tensor,
    noise: torch.Tensor,
    wanted: torch.Tensor,
    asked: torch.Tensor,
) -> torch.Tensor:
    whole, errors = (wanted.sum(1), [])
    with torch.no_grad():
        floor, level = (own_floor(whole - noise), whole.square().mean((1, 2)))
        own = floor * (floor_powers(floor) < OWN_HISS * level[:, None])
    for fft in RESOLUTIONS:
        with torch.no_grad():
            true = spectra(noise, fft)
            size = (
                true.abs()
                + (spectra(whole, fft) - true).abs()
                + (CELL_QUIET * (0.375 * fft * level) ** 0.5)[:, None, None, None]
                + QUIET
            )
            free = (
                OWN_TIMES
                * (own[:, bands_of(fft, said.device)] * fft).sqrt()[:, None, :, None]
                + true.abs() * ~known_cells(true, floor, fft)[:, None]
            )
            weight = 1 / (
                torch.arange(fft // 2 + 1, device=said.device) * RATE / fft
            ).clamp(min=EVEN_UP_TO_HZ)
            weight = weight / weight.mean()
        wrong = functional.relu((spectra(said, fft) - true).abs() - free) / size
        errors.append(((wrong * weight[:, None]).flatten(1).mean(1) * asked).mean())
    return sum(errors) / len(errors)


@torch.no_grad()
def known_share(noise: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
    true = spectra(noise, FLOOR_FFT)
    power = true.abs().square().mean(1)
    return (power * known_cells(true, own_floor(rest), FLOOR_FFT)).sum(
        (1, 2)
    ) / power.sum((1, 2)).clamp(min=1e-12)
