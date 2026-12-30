# ruff: noqa: PLR2004
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional

from musetric_toolkit.stem_training.cleaner import (
    BLOCK_SECONDS,
    FFTS,
    POWER,
    QUIET,
    Cleaner,
    by_ear,
    squeezed,
)
from musetric_toolkit.stem_training.examples import smooth_size
from musetric_toolkit.stem_training.song_unet import (
    BINS,
    HALVINGS,
    RATE,
    SILENCE,
    SongUNetConfig,
)

FLOOR_CHANNELS = 2
OVER_FLOOR_DB, FLOOR_POWER = (20.0, 1e-14)
TOO_MUCH, OF_THE_NOISE = (2.0, 0.5)
SEAM_BEFORE, SEAM_BINS = (2, 34)
HEARD_FROM_HZ, CUT_WIDE_HZ = (20.0, 2.0)
SUNG_STEP, SUNG_WITHIN_DB, SUNG_EDGE, SUNG_HZ, TONE_TO_HZ = (
    1024,
    15.0,
    3,
    (150.0, 8000.0),
    4000.0,
)
NEAR_NOISE_DB, PARTIAL_OVER_DB, GUARD_HZ, GUARD_SHARE, LAID_S = (
    6.0,
    20.0,
    28.0,
    0.02,
    0.5,
)
LOST_THERE, DEAR_HZ = (0.25, (300.0, 2400.0))
LEVEL_BINS, LEVEL_S, COVERED_DB, PATCH_DB = (5, 0.12, 3.0, 3.0)


@dataclass(frozen=True)
class NoiseTakerConfig(SongUNetConfig):
    frames: int = 272
    masks: int = 1
    gates: int = 1
    seams: bool = False
    heard_from_hz: float = 0.0
    whole_under_db: float = 0.0


class EnterWithFloor(nn.Module):

    def __init__(self, cells: nn.Conv2d, bands: int) -> None:
        super().__init__()
        self.cells, self.given = (cells, None)
        self.floor = nn.Conv2d(
            FLOOR_CHANNELS * bands, cells.out_channels, 3, padding=1, bias=False
        )
        nn.init.zeros_(self.floor.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cells(x) + self.floor(self.given)


class NoiseTaker(Cleaner):

    def __init__(self, config: NoiseTakerConfig | None = None) -> None:
        super().__init__(config or NoiseTakerConfig())
        self.enter = EnterWithFloor(self.enter, self.config.bands)

    def heard(self, wave: torch.Tensor) -> torch.Tensor:
        return (
            from_hertz_up(wave, self.config.heard_from_hz)
            if self.config.heard_from_hz
            else wave
        )

    def told_of_floor(
        self, spectrum: torch.Tensor, floor: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        batch, _, _, frames = spectrum.shape
        power = spectrum[:, :, :BINS].abs().square().mean(1) / self.taper.square().sum()
        over = (
            10
            * torch.log10((power + FLOOR_POWER) / (floor[:, :BINS, None] + FLOOR_POWER))
            / OVER_FLOOR_DB
        )
        given = (
            torch.stack((over.clamp(-1, 3), torch.ones_like(over)), 1)
            * known[:, None, None, None]
        )
        given = functional.pad(given, (0, -frames % 2**HALVINGS))
        return (
            given.reshape(
                batch, FLOOR_CHANNELS, self.config.bands, BINS // self.config.bands, -1
            )
            .transpose(1, 2)
            .flatten(1, 2)
        )

    def mask_of(
        self,
        spectrum: torch.Tensor,
        levels: torch.Tensor,
        start: torch.Tensor,
        floor: torch.Tensor,
        known: torch.Tensor,
    ) -> torch.Tensor:
        self.enter.given = self.told_of_floor(spectrum, floor, known)
        masks = self.masks_of(spectrum, levels, start)
        return over_the_seams(masks, self.config.bands) if self.config.seams else masks

    def forward(
        self,
        windows: torch.Tensor,
        levels: torch.Tensor,
        start: torch.Tensor,
        floor: torch.Tensor,
        known: torch.Tensor,
    ) -> torch.Tensor:
        spectrum = self.spectrum(windows)
        return self.through(
            self.mask_of(spectrum, levels, start, floor, known),
            spectrum,
            windows.shape[-1],
        )[:, 0]

    @torch.no_grad()
    def noise_in(  # noqa: PLR0913
        self,
        wave: torch.Tensor,
        parts: torch.Tensor | None = None,
        floors: torch.Tensor | None = None,
        known: torch.Tensor | None = None,
        floor_seconds: float = 1.0,
        batch: int = 2,
    ) -> torch.Tensor:
        wave, parts = (self.heard(wave), None if parts is None else self.heard(parts))
        parts = wave[None] if parts is None else parts
        length, window, block = (
            wave.shape[1],
            self.config.window,
            BLOCK_SECONDS * RATE,
        )
        overlap, level = (window // 2, wave.square().mean().sqrt())
        step = window - overlap
        out = wave.new_zeros(len(parts), 2, length + window)
        if level < SILENCE:
            return out[..., :length]
        padded, given = (
            functional.pad(wave / level, (overlap, window)),
            functional.pad(parts, (overlap, window)),
        )
        rise = (
            torch.linspace(0, torch.pi / 2, overlap + 2, device=wave.device)[1:-1]
            .sin()
            .square()
        )
        fade, weight = (
            torch.ones(window, device=wave.device),
            wave.new_zeros(length + window),
        )
        fade[:overlap], fade[step:] = (rise, rise.flip(0))
        for starts in torch.arange(0, length + overlap, step).split(batch):
            middles = starts - overlap + window // 2
            begins = [
                max(0, min(middle - block // 2, length - block))
                for middle in middles.tolist()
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
            at = (
                (middles.to(wave.device) / RATE / floor_seconds)
                .round()
                .long()
                .clamp(min=0)
            )
            row = (
                wave.new_zeros(len(starts), BINS + 1)
                if floors is None
                else floors[at.clamp(max=len(floors) - 1)] / level.square()
            )
            told = (
                wave.new_zeros(len(starts))
                if known is None
                else known[at.clamp(max=len(known) - 1)].float()
            )
            spectrum = self.spectrum(
                torch.stack([padded[:, start : start + window] for start in starts])
            )
            masks = taken_whole(
                self.mask_of(spectrum, levels, within, row, told),
                self.config.whole_under_db,
            )
            for start, mask in zip(starts.tolist(), masks, strict=False):
                pieces = self.spectrum(given[..., start : start + window])
                found = (
                    self.through(
                        mask[None].expand(len(parts), *mask.shape), pieces, window
                    )[:, 0]
                    * fade
                )
                first = max(0, overlap - start)
                into = start - overlap + first
                size = min(window - first, out.shape[-1] - into)
                out[..., into : into + size] += found[..., first : first + size]
                weight[into : into + size] += fade[first : first + size]
        return out[..., :length] / weight[:length]


def from_hertz_up(wave: torch.Tensor, lowest: float) -> torch.Tensor:
    size = smooth_size(wave.shape[-1])
    hertz = torch.fft.rfftfreq(size, 1 / RATE, device=wave.device)
    kept = ((hertz - lowest) / CUT_WIDE_HZ + 1).clamp(0, 1)
    return torch.fft.irfft(torch.fft.rfft(wave, n=size) * kept, n=size)[
        ..., : wave.shape[-1]
    ]


def taken_whole(masks: torch.Tensor, under_db: float) -> torch.Tensor:
    if not under_db:
        return masks
    return torch.where(
        (1 - masks).abs() < 10 ** (-under_db / 20) * masks.abs(),
        torch.ones_like(masks),
        masks,
    )


def over_the_seams(masks: torch.Tensor, bands: int) -> torch.Tensor:
    size, much, out = (masks.shape[-2], masks.abs(), masks.clone())
    beside, rise = (
        SEAM_BINS // 4,
        torch.linspace(0, 1, SEAM_BINS, device=masks.device)[:, None],
    )
    for seam in range(BINS // bands, BINS, BINS // bands):
        first, last = (seam - SEAM_BEFORE, seam - SEAM_BEFORE + SEAM_BINS)
        below, above = (
            much[..., low : min(size, low + beside), :].amax(-2, keepdim=True)
            for low in (first - beside, last)
        )
        most = below * (1 - rise) + above * rise
        out[..., first:last, :] = masks[..., first:last, :] * (
            most / much[..., first:last, :].clamp(min=1e-09)
        ).clamp(max=1)
    return out


def network_from(
    path: str, device_name: str, most_gib: float = 2.5, **changed
) -> tuple[NoiseTaker, torch.device]:
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            most_gib * 2**30 / torch.cuda.mem_get_info()[1]
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = NoiseTaker(replace(NoiseTakerConfig(**state["config"]), **changed))
    model.load_state_dict(state["weights"])
    return (model.to(device).eval(), device)


@torch.no_grad()
def begun_from(model: NoiseTaker, weights: dict[str, torch.Tensor]) -> None:
    if any(name.startswith("enter.cells.") for name in weights):
        model.load_state_dict(weights)
        return
    last, state = (f"head.{len(model.head) - 1}", model.state_dict())
    for name, value in weights.items():
        name = (  # noqa: PLW2901
            name.replace("enter.", "enter.cells.", 1)
            if name.startswith("enter.")
            else name
        )
        if not name.startswith((last, "sounding", "whose", "together")):
            state[name] = value
    model.load_state_dict(state)


@torch.no_grad()
def sung_loud(voice: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(4 * SUNG_STEP, device=voice.device)
    power = (
        torch.stft(
            voice.mean(0), len(window), SUNG_STEP, window=window, return_complex=True
        )
        .abs()
        .square()
    )
    hertz = torch.fft.rfftfreq(len(window), 1 / RATE, device=voice.device)
    heard = (hertz >= SUNG_HZ[0]) & (hertz < SUNG_HZ[1])
    whole, toned = (power[heard].sum(0), power[heard & (hertz < TONE_TO_HZ)].sum(0))
    sounding = whole[whole > whole.max() * 0.0001]
    if not len(sounding):
        return torch.zeros_like(whole)
    loud = (whole > torch.quantile(sounding, 0.95) * 10 ** (-SUNG_WITHIN_DB / 10)) & (
        toned > whole / 2
    )
    return (
        1
        - functional.max_pool1d((~loud).float()[None], 2 * SUNG_EDGE + 1, 1, SUNG_EDGE)[
            0
        ]
    )


@torch.no_grad()
def near_the_noise(
    voice: torch.Tensor, noise: torch.Tensor, sung: torch.Tensor, fft: int
) -> torch.Tensor:
    voice, noise = (part.square().sum(-1) ** (1 / POWER) for part in (voice, noise))
    bins, frames, step = (voice.shape[-2], voice.shape[-1], fft // 4)
    long = max(1, round(LAID_S * RATE / step)) // 2
    laid = functional.avg_pool2d(
        noise, (3, 2 * long + 1), 1, (1, long), count_include_pad=False
    )
    at = (
        (torch.arange(frames, device=voice.device) * step / SUNG_STEP)
        .round()
        .long()
        .clamp(max=sung.shape[-1] - 1)
    )
    hertz = torch.arange(bins, device=voice.device) * RATE / fft
    reach = ((GUARD_HZ + GUARD_SHARE * hertz) * fft / RATE).ceil().long()
    middles = (voice > laid * 10 ** (PARTIAL_OVER_DB / 10)) & (
        voice >= functional.max_pool2d(voice, (3, 1), 1, (1, 0))
    )
    partials = functional.pad(middles.float().cumsum(-2), (0, 0, 1, 0))
    here = torch.arange(bins, device=voice.device)
    beside = (
        partials[..., (here + reach + 1).clamp(max=bins), :]
        - partials[..., (here - reach).clamp(min=0), :]
    )
    within = ((hertz >= DEAR_HZ[0]) & (hertz < DEAR_HZ[1]))[:, None]
    return (
        within
        & (voice <= laid * 10 ** (NEAR_NOISE_DB / 10))
        & (beside < 0.5)
        & (laid > QUIET)
        & (sung[:, at] > 0.5)[:, None, None]
    )


def even_level(sizes: torch.Tensor, fft: int) -> torch.Tensor:
    sides, long = (LEVEL_BINS // 2, max(1, round(LEVEL_S * RATE / (fft // 4)) // 2))
    return functional.avg_pool2d(
        sizes.flatten(0, 1),
        (LEVEL_BINS, 2 * long + 1),
        1,
        (sides, long),
        count_include_pad=False,
    ).unflatten(0, sizes.shape[:2])


def errors_by_level(
    found: torch.Tensor,
    wanted: torch.Tensor,
    clean: torch.Tensor,
    fft: int,
    too_much: float,
) -> torch.Tensor:
    a, b = (squeezed(found, fft), squeezed(wanted, fft))
    much, asked, sung = (
        (part.square().sum(-1) + QUIET).sqrt() for part in (a, b, squeezed(clean, fft))
    )
    level = even_level(asked, fft)
    covered = even_level(sung, fft) > level * 10 ** (COVERED_DB * POWER / 20)
    apart = (a - b).square().sum(-1).add(QUIET).sqrt() + (much - asked).clamp(min=0)
    by_level = (even_level(much, fft) - level).abs() + too_much * (
        much - level * 10 ** (PATCH_DB * POWER / 20)
    ).clamp(min=0)
    return (
        torch.where(covered, by_level, apart).mean((1, 3)) * by_ear(fft, found.device)
    ).sum(1)


def errors_of(  # noqa: PLR0913
    found: torch.Tensor,
    wanted: torch.Tensor,
    fft: int,
    too_much: float,
    there: torch.Tensor | None = None,
    too_little: float = 1.0,
) -> torch.Tensor:
    a, b = (squeezed(found, fft), squeezed(wanted, fft))
    cells = (a - b).square().sum(-1).add(QUIET).sqrt()
    much, asked = (
        (a.square().sum(-1) + QUIET).sqrt(),
        (b.square().sum(-1) + QUIET).sqrt(),
    )
    if there is not None:
        cells = torch.where(there & (much < asked), too_little * cells, cells)
    return (
        (cells + too_much * (much - asked).clamp(min=0)).mean((1, 3))
        * by_ear(fft, found.device)
    ).sum(1)


def backward(  # noqa: PLR0913
    noise: torch.Tensor,
    windows: torch.Tensor,
    wanted: torch.Tensor,
    too_much: float = TOO_MUCH,
    sung: torch.Tensor | None = None,
    dear: float = 0.0,
    by_level: bool = False,
) -> torch.Tensor:
    leaf, told = (noise.detach().requires_grad_(), noise.new_zeros(len(noise), 2))
    for fft in FFTS:
        there = (
            near_the_noise(
                squeezed(windows - wanted, fft), squeezed(wanted, fft), sung, fft
            )
            if dear and sung is not None
            else None
        )
        taken = (
            errors_by_level(leaf, wanted, windows - wanted, fft, too_much)
            if by_level
            else errors_of(leaf, wanted, fft, too_much, there, 1 + dear)
        ) / len(FFTS)
        kept = errors_of(
            windows - leaf, windows - wanted, fft, 0.0, there, LOST_THERE
        ) / len(FFTS)
        (
            (OF_THE_NOISE * taken + (1 - OF_THE_NOISE) * kept).sum() / len(noise)
        ).backward()
        told += torch.stack((taken, kept), 1).detach()
    noise.backward(leaf.grad)
    return told
