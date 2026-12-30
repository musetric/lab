from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from musetric_toolkit.stem_training.cleaner import by_ear
from musetric_toolkit.stem_training.noise_taker import NoiseTaker, NoiseTakerConfig
from musetric_toolkit.stem_training.song_unet import RATE, SAMPLES_PER_TOKEN

NOISE, SOUND = range(2)
OCTAVES_HZ = tuple(31.25 * 2**step for step in range(1, 10))
QUIETEST, QUIETEST_OCTAVE, QUIETEST_FRAMES = (0.05, 1 / 6, 5)
DEAD, LEAST_QUIET, NEVER_UNDER = (1e-12, 1e-10, 0.001)
SHUT = 10 ** (-8.5)
FAR_OVER = 20.0
MOST_SAID, NEVER_OVER, LEAST_ASKED = (40.0, 1000000000000.0, 0.1)


@dataclass(frozen=True)
class TwoLoudnessesConfig(NoiseTakerConfig):
    seams: bool = True
    depth: int = 8


class TwoLoudnesses(NoiseTaker):

    def __init__(self, config: TwoLoudnessesConfig | None = None) -> None:
        super().__init__(config or TwoLoudnessesConfig())

    def told_of_floor(
        self, spectrum: torch.Tensor, floor: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        given = super().told_of_floor(spectrum, floor, known)
        return self.neighbours_meet(
            given.unflatten(1, (self.config.bands, -1)), 1, 3
        ).flatten(1, 2)

    def power(self, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.abs().square().mean(-3) / self.taper.square().sum()

    def power_of(self, waves: torch.Tensor) -> torch.Tensor:
        return self.power(self.spectrum(waves))

    def said(
        self,
        spectrum: torch.Tensor,
        levels: torch.Tensor,
        start: torch.Tensor,
        quiet: torch.Tensor,
    ) -> torch.Tensor:
        batch, sides, bins, frames = spectrum.shape
        self.enter.given = self.told_of_floor(spectrum, quiet, quiet.new_ones(batch))
        rows = (
            torch.view_as_real(spectrum / self.taper.square().sum().sqrt())
            .transpose(1, 2)
            .reshape(batch, bins * sides, frames, 2)
        )
        with torch.autocast(spectrum.device.type, torch.bfloat16):
            said, _ = self.network(rows, self.song(levels), start / SAMPLES_PER_TOKEN)
        return said.float().unflatten(2, (bins, sides)).sum((3, 5)) / 2

    def loudnesses(
        self,
        spectrum: torch.Tensor,
        levels: torch.Tensor,
        start: torch.Tensor,
        quiet: torch.Tensor,
    ) -> torch.Tensor:
        said = self.said(spectrum, levels, start, quiet).clamp(max=MOST_SAID).exp()
        quiet = quiet[:, :, None]
        return (
            torch.stack(
                (
                    quiet * said[:, NOISE],
                    (self.power(spectrum) + quiet) * said[:, SOUND],
                ),
                1,
            )
            + NEVER_UNDER * quiet[:, None]
        )

    def told(
        self,
        windows: torch.Tensor,
        levels: torch.Tensor,
        start: torch.Tensor,
        quiet: torch.Tensor,
    ) -> torch.Tensor:
        return self.loudnesses(self.spectrum(windows), levels, start, quiet)


def quietest(power: torch.Tensor) -> torch.Tensor:
    level = power.mean()
    if level <= DEAD:
        return power.new_full((len(power),), LEAST_QUIET)
    alive = power.mean(0) > SHUT * level
    power = power[:, alive]
    frames = min(QUIETEST_FRAMES, power.shape[1])
    summed = functional.pad(
        functional.avg_pool1d(power[None], frames, 1)[0].double().cumsum(0),
        (0, 0, 1, 0),
    )
    bins = torch.arange(len(power), device=power.device)
    first = (bins * 2 ** (-QUIETEST_OCTAVE / 2)).round().long()
    last = (bins * 2 ** (QUIETEST_OCTAVE / 2)).round().long().clamp(
        max=len(power) - 1
    ) + 1
    even = (summed[last] - summed[first]) / (last - first)[:, None]
    lowest = even.kthvalue(int(QUIETEST * even.shape[1]) + 1, 1).values
    return lowest.clamp(min=float(level) * LEAST_QUIET).to(power.dtype)


def octave_of(hertz: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(
        hertz, torch.tensor(OCTAVES_HZ, device=hertz.device), right=True
    )


@dataclass
class Truth:
    noise: torch.Tensor
    counted: torch.Tensor
    limit: torch.Tensor
    top_hz: torch.Tensor

    def for_bins(self, fft: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hertz = torch.arange(fft // 2 + 1, device=self.counted.device) * RATE / fft
        octave, weight = (
            octave_of(hertz),
            by_ear(fft, hertz.device) * (hertz[None] < self.top_hz[:, None]),
        )
        limit = self.limit[:, octave]
        return (
            self.counted[:, octave],
            limit.clamp(max=NEVER_OVER),
            weight[:, :, None] * limit.isfinite(),
        )


def slowly_over(over: torch.Tensor) -> torch.Tensor:
    return torch.where(
        over > FAR_OVER,
        FAR_OVER * (1 + (over.clamp(min=FAR_OVER) / FAR_OVER).log()),
        over,
    )


def loudness_costs(
    told: torch.Tensor, true: torch.Tensor, quiet: torch.Tensor, truth: Truth, fft: int
) -> torch.Tensor:
    counted, limit, weight = truth.for_bins(fft)
    alive = (true.sum((1, 2)) > DEAD * true.shape[2])[:, None].float()
    weight = weight * alive
    over, rise = (true / told, (told / quiet[:, None, :, None]).log())
    noise = counted * (slowly_over(over[:, NOISE]) + rise[:, NOISE]) + (1 - counted) * (
        told[:, NOISE] / limit
    ).log().clamp(min=0)
    costs = (
        torch.stack((noise, counted * (over[:, SOUND] + rise[:, SOUND])), 1)
        * weight[:, None]
    )
    return (
        costs.sum((2, 3))
        / torch.maximum(
            weight.sum((1, 2)), LEAST_ASKED * alive.sum((1, 2)).clamp(min=1)
        )[:, None]
    )


def learn_loudnesses(  # noqa: PLR0913
    model: TwoLoudnesses,
    windows: torch.Tensor,
    levels: torch.Tensor,
    start: torch.Tensor,
    quiet: torch.Tensor,
    truth: Truth,
) -> torch.Tensor:
    true = torch.stack(
        (model.power_of(truth.noise), model.power_of(windows - truth.noise)), 1
    )
    costs = loudness_costs(
        model.told(windows, levels, start, quiet), true, quiet, truth, model.config.fft
    )
    (costs.sum() / 2 / len(costs)).backward()
    return costs.detach()
