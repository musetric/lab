# ruff: noqa: PLR2004
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.cleaner import Cleaner, CleanerConfig
from musetric_toolkit.stem_training.shapes import built
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SAMPLES_PER_TOKEN,
    SILENCE,
    STEMS,
)

if TYPE_CHECKING:
    from pathlib import Path

VOICELESS = 4
STEP = 8 * RATE
EFFECT = STEMS.index("fx")
BESIDE, STILL_FRAMES, STILL_SHARE = (9, 15, 0.1)
LIVING_DB, QUIET_SHARE = (-100.0, 0.1)
MARK_FRAMES, NEAR_FRAMES = (250, 750)
FINE = 4096
EARS = (
    100,
    200,
    300,
    400,
    510,
    630,
    770,
    920,
    1080,
    1270,
    1480,
    1720,
    2000,
    2320,
    2700,
    3150,
    3700,
    4400,
    5300,
    6400,
    7700,
    9500,
    12000,
    15500,
    20000,
)
EAR_FINE, EVEN_FRAMES, CHANCE = (2048, 5, 4.3)
REST_FRAMES, SHY_FRAMES, SOFT_FRAMES, GAP_FRAMES, BESIDE_FRAMES = (11, 2, 5, 2, 2)
NOISE_SHARE, SURELY_SUNG_DB, SEEN_SHARE = (0.7, -25.0, 0.04)
BREATHED, BREATH_DB = (slice(EARS.index(630), EARS.index(7700)), 4.0)
LOWEST_SUNG, SUNG_DB, PEAK_DB, EDGE_SHARE, EDGES = (
    (43, 1000),
    20.0,
    25.0,
    0.8,
    (55.0, 130.0),
)


def beyond(mask: torch.Tensor, limit: float) -> torch.Tensor:
    if not limit:
        return mask
    size = mask.abs()
    return mask * ((size - limit) / (1 - limit)).clamp(0, 1) / size.clamp(min=1e-06)


def power_of_frames(wave: torch.Tensor, hop: int) -> torch.Tensor:
    power = functional.avg_pool1d(
        functional.pad(wave.square().mean(0), (hop // 2, hop))[None, None], hop
    )[..., : wave.shape[1] // hop + 1]
    return functional.avg_pool1d(
        power, EVEN_FRAMES, 1, EVEN_FRAMES // 2, count_include_pad=False
    )[0, 0]


def under_the_loud(power: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(power / power[power >= power.max() / 1000].mean() + 1e-14)


def quiet_frames(wave: torch.Tensor, hop: int) -> torch.Tensor:
    level = under_the_loud(power_of_frames(wave, hop))
    alive = level > LIVING_DB
    return alive & (level <= level[alive].quantile(QUIET_SHARE) + 1)


def in_the_pauses(sums: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    apart = (
        torch.arange(len(counts), device=counts.device)[:, None]
        - torch.arange(len(counts), device=counts.device)
    ) * MARK_FRAMES
    near = torch.exp(-0.5 * (apart / NEAR_FRAMES).square()) + 0.001
    return (
        torch.einsum("ab,bsf->asf", near, sums)
        / (near @ counts).clamp(min=1e-09)[:, None, None]
    )


def quietest(sound: torch.Tensor) -> torch.Tensor:
    _sides, _bins, frames = sound.shape
    level = functional.avg_pool2d(
        sound[None],
        (BESIDE, STILL_FRAMES),
        1,
        (BESIDE // 2, STILL_FRAMES // 2),
        count_include_pad=False,
    )[0]
    return level.kthvalue(1 + int(STILL_SHARE * (frames - 1)), -1).values


def heard_levels(wave: torch.Tensor, hop: int) -> torch.Tensor:
    window, edges = (
        torch.hann_window(EAR_FINE, device=wave.device),
        [round(edge * EAR_FINE / RATE) for edge in EARS],
    )
    summed = 0
    for side in wave:
        power = (
            torch.stft(side, EAR_FINE, hop, window=window, return_complex=True)
            .abs()
            .square()
        )
        summed = summed + torch.stack(
            [power[low:high].sum(0) for low, high in itertools.pairwise(edges)]
        )
    even = functional.avg_pool1d(
        summed[None], EVEN_FRAMES, 1, EVEN_FRAMES // 2, count_include_pad=False
    )[0]
    return 10 * torch.log10(even / even.sum(0).max().clamp(min=1e-20) + 1e-14)


def shrunk(where: torch.Tensor, frames: int) -> torch.Tensor:
    return -functional.max_pool1d(-where[None, None], 2 * frames + 1, 1, frames)[0, 0]


def lasting(rests: torch.Tensor) -> torch.Tensor:
    whole = shrunk(-shrunk(-rests.float(), GAP_FRAMES), GAP_FRAMES)
    long = -shrunk(-shrunk(whole, REST_FRAMES // 2), REST_FRAMES // 2)
    return functional.avg_pool1d(
        shrunk(long, SHY_FRAMES + SOFT_FRAMES // 2)[None, None],
        SOFT_FRAMES,
        1,
        SOFT_FRAMES // 2,
    )[0, 0]


def true_pauses(
    wave: torch.Tensor, noise: torch.Tensor, hop: int, over: float
) -> torch.Tensor:
    levels = heard_levels(wave, hop)
    count, marks = (levels.shape[1], range(0, levels.shape[1], MARK_FRAMES))
    floors = []
    for mark in marks:
        near = levels[:, max(0, mark - 2 * NEAR_FRAMES) : mark + 2 * NEAR_FRAMES]
        floors.append(
            near.kthvalue(1 + int(QUIET_SHARE * (near.shape[1] - 1)), 1).values
        )
    floor = torch.stack(floors, 1)[
        :,
        (
            (torch.arange(count, device=wave.device) + MARK_FRAMES // 2) // MARK_FRAMES
        ).clamp(max=len(marks) - 1),
    ]
    width = torch.tensor(
        [high - low for low, high in itertools.pairwise(EARS)], device=wave.device
    )
    slack = over + CHANCE * 4.34 / (width * EVEN_FRAMES * hop / RATE).sqrt()
    power = power_of_frames(wave, hop)
    said = (power_of_frames(noise, hop) > NOISE_SHARE * power) & (
        under_the_loud(power) < SURELY_SUNG_DB
    )
    alive = torch.minimum(levels.amax(0), floor.amax(0)) > LIVING_DB
    breathes = (levels[BREATHED] - floor[BREATHED]).mean(0) > BREATH_DB
    still = alive & ~breathes & (levels <= floor + slack[:, None]).all(0)
    seen = (
        functional.avg_pool1d(
            (lasting(still) > 0.5).float()[None, None],
            4 * NEAR_FRAMES + 1,
            1,
            2 * NEAR_FRAMES,
            count_include_pad=False,
        )[0, 0]
        >= SEEN_SHARE
    )
    return torch.stack((lasting(still & seen), lasting((still | alive & said) & seen)))


def lowest_note(wave: torch.Tensor) -> float:
    window = torch.hann_window(FINE, device=wave.device)
    power = sum(
        torch.stft(side, FINE, RATE // 10, window=window, return_complex=True)
        .abs()
        .square()
        for side in wave
    )
    first, last = (int(edge * FINE / RATE) for edge in LOWEST_SUNG)
    whole = power.sum(0)
    sung = power[:, whole > whole.max() * 10 ** (-SUNG_DB / 10)]
    peaks = (sung[first:last] >= sung[first - 1 : last - 1]) & (
        sung[first:last] >= sung[first + 1 : last + 1]
    )
    peaks &= sung[first:last] > sung[: last * 4].amax(0) * 10 ** (-PEAK_DB / 10)
    lowest = torch.where(peaks.any(0), peaks.float().argmax(0), last - first) + first
    return float(lowest.float().quantile(0.01)) * RATE / FINE


def under_the_voice(wave: torch.Tensor, bins: int) -> torch.Tensor:
    edge = min(EDGES[1], max(EDGES[0], EDGE_SHARE * lowest_note(wave)))
    hertz = torch.arange(bins, device=wave.device) * RATE / (2 * (bins - 1))
    return ((edge - hertz) / (0.25 * edge)).clamp(0, 1)


class OldNetwork:

    def __init__(
        self,
        state: dict,
        device: torch.device,
        limits: tuple[float, float] = (0.0, 0.0),
        over_floor: float | None = None,
        pauses: float | None = None,
    ) -> None:
        self.model = (
            built({**state["config"], "voiceless": VOICELESS}).to(device).eval()
        )
        self.model.load_state_dict(state["weights"])
        self.limits, self.over_floor, self.pauses = (limits, over_floor, pauses)

    def masks_of(
        self, windows: torch.Tensor, levels: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        model = self.model
        spectrum = self.spectrum(windows) / model.taper.square().sum().sqrt()
        batch, sides, bins, frames = spectrum.shape
        rows = (
            torch.view_as_real(spectrum)
            .transpose(1, 2)
            .reshape(batch, bins * sides, frames, 2)
        )
        with torch.autocast(windows.device.type, torch.bfloat16):
            said, _ = model.network(rows, model.song(levels), start / SAMPLES_PER_TOKEN)
        voices = torch.view_as_complex(said[:, : model.masks].float().contiguous())
        reverb, noise = (
            beyond(voices[:, EFFECT], self.limits[0]),
            beyond(1 - voices.sum(1), self.limits[1]),
        )
        return (
            torch.stack((reverb, noise), 1)
            .reshape(batch, 2, bins, sides, frames)
            .transpose(2, 3)
        )

    def spectrum(self, waves: torch.Tensor) -> torch.Tensor:
        config = self.model.config
        return torch.stft(
            waves.flatten(0, -2),
            config.fft,
            config.hop,
            window=self.model.taper,
            return_complex=True,
        ).unflatten(0, waves.shape[:-1])

    @torch.no_grad()
    def taken_out(
        self, wave: torch.Tensor, parts: torch.Tensor | None = None, batch: int = 4
    ) -> torch.Tensor:
        parts, config = (wave[None] if parts is None else parts, self.model.config)
        length, window, count = (wave.shape[1], config.window, len(parts))
        level = wave.square().mean().sqrt() + SILENCE
        levels = self.model.song_levels(wave / level)[None]
        padded, given = (
            functional.pad(wave / level, (0, window)),
            functional.pad(parts, (0, window)),
        )
        rise = torch.linspace(0.001, 1, window - STEP, device=wave.device)
        fade = torch.ones(window, device=wave.device)
        fade[: window - STEP], fade[STEP:] = (rise, rise.flip(0))
        out, weight = (
            wave.new_zeros(count, 2, 2, length + window),
            wave.new_zeros(length + window),
        )
        for starts in torch.arange(0, length, STEP).split(batch):
            masks = self.masks_of(
                torch.stack([padded[:, start : start + window] for start in starts]),
                levels.expand(len(starts), *levels.shape[1:]),
                starts.to(wave.device, torch.float32),
            )
            for start, mask in zip(starts.tolist(), masks, strict=False):
                pieces = (
                    mask[None]
                    * self.spectrum(given[..., start : start + window])[:, None]
                ).flatten(0, 2)
                found = torch.istft(
                    pieces,
                    config.fft,
                    config.hop,
                    window=self.model.taper,
                    length=window,
                ).reshape(count, 2, 2, window)
                out[..., start : start + window] += found * fade
                weight[start : start + window] += fade
        out = out[..., :length] / weight[:length]
        if self.over_floor is not None and length >= self.model.config.fft:
            self.quieten(wave, parts, out)
        return out

    def quieten(
        self, wave: torch.Tensor, parts: torch.Tensor, out: torch.Tensor
    ) -> None:
        length, config = (wave.shape[1], self.model.config)
        hop, block, beside = (config.hop, MARK_FRAMES * config.hop, 6 * config.hop)
        still, noise = (quiet_frames(wave, hop), out[:, 1].sum(0))
        marks = range(0, max(1, length - config.fft), block)
        sums, counts, floors = ([], [], [])
        for start in marks:
            sound = (
                self.spectrum(noise[:, start : start + block + config.fft])
                .abs()
                .square()[..., :MARK_FRAMES]
            )
            held = still[start // hop :][: sound.shape[-1]].float()
            sums.append((sound[..., : len(held)] * held).sum(-1))
            counts.append(held.sum())
            around = noise[:, max(0, start - 2 * block) : start + 3 * block]
            floors.append(quietest(self.spectrum(around).abs().square()))
        most = torch.minimum(
            in_the_pauses(torch.stack(sums), torch.stack(counts)), torch.stack(floors)
        ) * 10 ** (self.over_floor / 10)
        low = under_the_voice(wave, config.fft // 2 + 1)[:, None]
        rests = (
            true_pauses(wave, noise, hop, self.pauses)
            if self.pauses is not None
            else wave.new_zeros(2, length // hop + 1)
        )
        rise, done = (
            torch.linspace(0, 1, 2 * beside, device=wave.device),
            torch.zeros_like(out),
        )
        for at, start in enumerate(marks):
            goes_on = at + 1 < len(marks)
            first, last = (
                max(0, start - 2 * beside),
                (
                    start + block + 2 * beside
                    if goes_on and start + block + 2 * beside < length
                    else length
                ),
            )
            weight = torch.ones(last - first, device=wave.device)
            if start:
                weight[:beside], weight[beside : 3 * beside] = (
                    0,
                    rise[: max(0, last - first - beside)],
                )
            if goes_on:
                end = start + block - beside - first
                weight[end : end + 2 * beside] = 1 - rise[: last - first - end]
                weight[end + 2 * beside :] = 0
            done[..., first:last] += weight * self.quiet(
                parts[..., first:last],
                out[..., first:last],
                most[at],
                low,
                rests[:, first // hop :],
            )
        out.copy_(done)

    def quiet(
        self,
        parts: torch.Tensor,
        out: torch.Tensor,
        most: torch.Tensor,
        low: torch.Tensor,
        rests: torch.Tensor,
    ) -> torch.Tensor:
        config, made = (self.model.config, torch.empty_like(out))
        kept = (
            (
                most[..., None]
                / self.spectrum(out[:, 1].sum(0)).abs().square().clamp(min=1e-20)
            )
            .clamp(max=1)
            .sqrt()
        )
        still, said = rests[:, : kept.shape[-1]]
        kept = torch.maximum(
            kept,
            functional.max_pool1d(
                said[None, None], 2 * BESIDE_FRAMES + 1, 1, BESIDE_FRAMES
            )[0, 0],
        )
        low = torch.maximum(low, still)

        def back(spectrum):
            return torch.istft(
                spectrum,
                config.fft,
                config.hop,
                window=self.model.taper,
                length=out.shape[-1],
            )

        for part, (reverb, noise), into in zip(parts, out, made, strict=False):
            into[0] = back(self.spectrum(reverb) * (1 - low))
            into[1] = back(
                self.spectrum(noise) * kept * (1 - low) + self.spectrum(part) * low
            )
        return made


def loaded(
    path: Path,
    device: torch.device,
    limits: tuple[float, float] = (0.0, 0.0),
    over_floor: float | None = None,
    pauses: float | None = None,
) -> Cleaner | OldNetwork:
    state = torch.load(path, map_location=device, weights_only=True)
    if "masks" not in state["config"]:
        return OldNetwork(state, device, limits, over_floor, pauses)
    model = Cleaner(CleanerConfig(**state["config"])).to(device).eval()
    model.load_state_dict(state["weights"])
    return model
