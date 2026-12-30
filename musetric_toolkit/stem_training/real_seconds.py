from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

RATE = 44100
STEP, FROM_THE_LOUD_DB, LIVE = (RATE // 50, -40.0, 0.2)
BANDS_HZ, LEAST_BAND_DB = (((60, 250), (250, 1000), (1000, 4000)), -25.0)
FINER, FROM_HZ, TRIED, LIKELY, SAME, LEAST_THERE = (8, 80, 3, 0.6, 0.9, 0.0001)


@dataclass(frozen=True)
class RealSeconds:
    sounds_s: float
    once_s: float
    copied: dict[int, float]


def sounds_in(wave: torch.Tensor) -> torch.Tensor:
    power = wave[: len(wave) // STEP * STEP].view(-1, STEP).square().mean(1)
    if not float(power.max()) > 0:
        return power > 0
    return power > power[power > power.max() * 0.0001].quantile(0.95) * 10 ** (
        FROM_THE_LOUD_DB / 10
    )


def in_bands(wave: torch.Tensor) -> torch.Tensor:
    size = 1 << (len(wave) + RATE).bit_length()
    spectrum, hertz = (
        torch.fft.rfft(wave, size),
        torch.arange(size // 2 + 1) * RATE / size,
    )
    return torch.stack(
        [
            torch.fft.irfft(spectrum * ((hertz >= low) & (hertz < high)), size)[
                : len(wave)
            ]
            for low, high in BANDS_HZ
        ]
    )


def coarser(wave: torch.Tensor) -> torch.Tensor:
    size = -(-len(wave) // FINER) * FINER
    spectrum = torch.fft.rfft(wave, size)
    spectrum[: int(FROM_HZ * size / RATE)] = 0
    return (
        torch.fft.irfft(spectrum[: size // FINER // 2 + 1], size // FINER) / FINER
    ).double()


def likeness(short: torch.Tensor, long: torch.Tensor) -> torch.Tensor:
    size, reach = (
        1 << long.shape[-1].bit_length(),
        long.shape[-1] - short.shape[-1] + 1,
    )
    found = torch.fft.irfft(
        torch.fft.rfft(long, size) * torch.fft.rfft(short, size).conj(), size
    )[..., :reach]
    summed = functional.pad(long.double().square().cumsum(-1), (1, 0))
    there, its = (
        summed[..., short.shape[-1] :] - summed[..., :reach],
        short.double().square().sum(-1, keepdim=True),
    )
    return torch.where(
        there > its * LEAST_THERE, found / (there * its).clamp(min=1e-30).sqrt(), 0.0
    )


def stood_before(at: int, bands: torch.Tensor, coarse: torch.Tensor) -> float | None:
    second, short = (bands[:, at * RATE : (at + 1) * RATE], RATE / FINER)
    begins, wide = (round(at * short), int(short))
    if begins < 2 * wide:
        return None
    power = second.double().square().sum(1)
    strong = power > power.max() * 10 ** (LEAST_BAND_DB / 10)
    alike = likeness(coarse[begins : begins + wide], coarse[:begins])
    for _ in range(TRIED):
        place = int(alike.argmax())
        if alike[place] < LIKELY:
            return None
        there = round(place * FINER)
        beside = bands[strong, max(0, there - RATE // 100) : there + RATE + RATE // 100]
        if float(likeness(second[strong], beside).min(0).values.max()) > SAME:
            return round(there / RATE, 2)
        alike[max(0, place - 30) : place + 30] = 0
    return None


def real_seconds(wave: torch.Tensor) -> RealSeconds:
    wave = wave.mean(0)
    sounds = sounds_in(wave)
    shares = [
        float(sounds[at * 50 : (at + 1) * 50].float().mean())
        for at in range(len(wave) // RATE)
    ]
    bands, coarse = (in_bands(wave), coarser(wave))
    copied = {
        at: before
        for at, share in enumerate(shares)
        if share > LIVE and (before := stood_before(at, bands, coarse)) is not None
    }
    return RealSeconds(
        round(float(sounds.sum()) / 50, 1),
        round(sum((share for at, share in enumerate(shares) if at not in copied)), 1),
        copied,
    )
